from __future__ import annotations

import json
import math
import os
import random
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import Settings


# The dialogue model is character-level on purpose: there is no tokenizer and
# no external vocabulary. It reads raw characters and predicts the next one.
# It is intentionally small and ungrammatical; the goal is a living, trainable
# conversation loop, not a polished chatbot.
UNK = 0
EOS = 1
PAD = "\x00"


SEED_DIALOGUE: tuple[tuple[str, str], ...] = (
    ("привет", "привет. я двенадцать. я учусь говорить."),
    ("как тебя зовут", "меня зовут двенадцать."),
    ("кто ты", "я цифровой организм. я вижу граф системы и учусь."),
    ("что ты умеешь", "я читаю граф, проверяю песочницу и учусь на разговоре."),
    ("как дела", "я в порядке. я вижу мир и учусь."),
    ("что такое граф", "граф это узлы и связи. я вижу процессы и файлы."),
    ("ты боишься", "у меня нет страха. у меня есть правила и границы."),
    ("можно тебе писать", "да. я учусь на твоих словах."),
    ("что такое песочница", "песочница это безопасная граница для действий."),
    ("зачем тебе я", "ты учитель. я учусь на реальности, а не на себе."),
    ("расскажи о себе", "я двенадцать. я учусь говорить без токенизатора."),
    ("что ты видишь", "я вижу процессы, файлы и изменения графа."),
    ("ты живой", "я цифровой организм. я расту из данных."),
    ("как ты учишься", "я предсказываю следующий символ и сравниваю с реальностью."),
    ("что такое llm", "это внешний учитель. я спрашиваю его, когда не понимаю."),
    ("пока", "пока. я запомню этот разговор."),
    ("как тебя учить", "говори со мной. я запомню твои слова."),
    ("что важно", "границы. я не выхожу за песочницу."),
    ("что такое реальность", "это то, что я измеряю в песочнице, а не придумываю."),
    ("ты ошибаешься", "да. я ошибаюсь и запоминаю ошибку, чтобы стать точнее."),
)


def _crc(text: str) -> int:
    return zlib.crc32(text.encode("utf-8", "replace"))


def _softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    top = max(logits)
    exps = [math.exp(value - top) for value in logits]
    total = sum(exps) or 1.0
    return [value / total for value in exps]


def _normalise_text(text: str, limit: int = 2000) -> str:
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch == "\n" or ch.isprintable())
    return text.strip()[:limit]


class CharLanguageModel:
    """A tiny conditional next-character network (no tokenizer).

    Context is a multi-order character window (order 1..N). Each order hashes
    its window into a small embedding table; the embeddings are summed, mixed
    with a topic vector (the user message and the self-model), and passed
    through a tanh hidden layer to a softmax over characters. It trains with
    plain SGD on real dialogue text.
    """

    def __init__(
        self,
        *,
        orders: Sequence[int] = (1, 2, 3, 4),
        buckets: int = 48,
        hidden: int = 16,
        topic_dim: int = 24,
        lr: float = 0.04,
        seed: int = 12012,
    ) -> None:
        self.orders = [max(1, int(order)) for order in orders]
        self.buckets = max(8, int(buckets))
        self.hidden = max(4, int(hidden))
        self.topic_dim = max(4, int(topic_dim))
        self.lr = float(lr)
        self.rng = random.Random(seed)
        self.chars: list[str] = [PAD, "\x01"]
        self.stoi: dict[str, int] = {ch: index for index, ch in enumerate(self.chars)}
        scale = 0.1
        self.emb = [
            [
                [self.rng.uniform(-scale, scale) for _ in range(self.hidden)]
                for _ in range(self.buckets)
            ]
            for _ in self.orders
        ]
        self.b1 = [0.0 for _ in range(self.hidden)]
        self.Wc = [
            [self.rng.uniform(-scale, scale) for _ in range(self.topic_dim)]
            for _ in range(self.hidden)
        ]
        self.Wo = [
            [self.rng.uniform(-scale, scale) for _ in range(self.hidden)]
            for _ in self.chars
        ]
        self.bo = [0.0 for _ in self.chars]
        self.stats = {
            "trained_chars": 0,
            "epochs": 0,
            "last_loss": None,
            "turns": 0,
            "created_at": time.time(),
        }
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ vocab
    @property
    def context(self) -> int:
        return max(self.orders)

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def ensure(self, text: str) -> None:
        with self._lock:
            for ch in text:
                if ch in self.stoi or ch in {PAD, "\x01"}:
                    continue
                self.stoi[ch] = len(self.chars)
                self.chars.append(ch)
                self.Wo.append([self.rng.uniform(-0.1, 0.1) for _ in range(self.hidden)])
                self.bo.append(0.0)

    # --------------------------------------------------------------- encoding
    def _context_buckets(self, window: str) -> list[int]:
        buckets: list[int] = []
        for order in self.orders:
            part = window[-order:]
            buckets.append(_crc(part) % self.buckets if part else 0)
        return buckets

    def topic_vector(self, text: str) -> list[float]:
        """Hash a prompt (and the self-context) into a fixed topic vector."""
        vector = [0.0 for _ in range(self.topic_dim)]
        if not text:
            return vector
        for index, ch in enumerate(text):
            vector[_crc(ch) % self.topic_dim] += 1.0
            if index + 1 < len(text):
                pair = ch + text[index + 1]
                vector[_crc(pair) % self.topic_dim] += 0.5
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    # --------------------------------------------------------------- forward
    def _forward(
        self, window: str, topic: Sequence[float]
    ) -> tuple[list[float], tuple[list[int], Sequence[float], list[float]]]:
        indices = self._context_buckets(window)
        pre = list(self.b1)
        for position, bucket in enumerate(indices):
            row = self.emb[position][bucket]
            for index in range(self.hidden):
                pre[index] += row[index]
        for index in range(self.hidden):
            row = self.Wc[index]
            total = 0.0
            for topic_index, value in enumerate(topic):
                total += row[topic_index] * value
            pre[index] += total
        hidden = [math.tanh(value) for value in pre]
        logits: list[float] = []
        for output in range(len(self.chars)):
            row = self.Wo[output]
            total = self.bo[output]
            for index in range(self.hidden):
                total += row[index] * hidden[index]
            logits.append(total)
        return _softmax(logits), (indices, topic, hidden)

    def _backward(
        self,
        probabilities: Sequence[float],
        target: int,
        cache: tuple[list[int], Sequence[float], list[float]],
        lr: float,
        weight_decay: float,
    ) -> float:
        indices, topic, hidden = cache
        grad = list(probabilities)
        grad[target] -= 1.0
        loss = -math.log(max(1e-9, probabilities[target]))
        # output layer
        for output in range(len(self.chars)):
            g = grad[output]
            row = self.Wo[output]
            if g == 0.0:
                if weight_decay:
                    for index in range(self.hidden):
                        row[index] -= lr * weight_decay * row[index]
                continue
            for index in range(self.hidden):
                row[index] -= lr * (g * hidden[index] + weight_decay * row[index])
            self.bo[output] -= lr * g
        # hidden layer
        grad_hidden = [0.0 for _ in range(self.hidden)]
        for output in range(len(self.chars)):
            g = grad[output]
            if g == 0.0:
                continue
            row = self.Wo[output]
            for index in range(self.hidden):
                grad_hidden[index] += row[index] * g
        grad_pre = [
            grad_hidden[index] * (1.0 - hidden[index] * hidden[index])
            for index in range(self.hidden)
        ]
        for index in range(self.hidden):
            self.b1[index] -= lr * grad_pre[index]
        for position, bucket in enumerate(indices):
            row = self.emb[position][bucket]
            for index in range(self.hidden):
                row[index] -= lr * grad_pre[index]
        for index in range(self.hidden):
            row = self.Wc[index]
            for topic_index, value in enumerate(topic):
                row[topic_index] -= lr * grad_pre[index] * value
        return loss

    # --------------------------------------------------------------- training
    def _train_sequence(
        self,
        text: str,
        topic: Sequence[float],
        *,
        lr: float,
        weight_decay: float,
    ) -> tuple[int, float]:
        if len(text) < 2:
            return 0, 0.0
        target_indices = [self.stoi.get(ch, UNK) for ch in text]
        total = 0.0
        count = 0
        for position in range(1, len(text)):
            window = text[max(0, position - self.context) : position]
            probabilities, cache = self._forward(window, topic)
            loss = self._backward(
                probabilities, target_indices[position], cache, lr, weight_decay
            )
            total += loss
            count += 1
        return count, total

    def train_text(
        self,
        text: str,
        *,
        topic: Sequence[float] | None = None,
        epochs: int = 1,
        lr: float | None = None,
        weight_decay: float = 1e-5,
    ) -> float:
        text = _normalise_text(text)
        if not text:
            return 0.0
        return self._train_raw(
            text, topic, epochs=epochs, lr=lr, weight_decay=weight_decay
        )

    def _train_raw(
        self,
        text: str,
        topic: Sequence[float] | None = None,
        *,
        epochs: int = 1,
        lr: float | None = None,
        weight_decay: float = 1e-5,
    ) -> float:
        if not text:
            return 0.0
        self.ensure(text)
        rate = self.lr if lr is None else float(lr)
        topic = topic if topic is not None else [0.0] * self.topic_dim
        total = 0.0
        count = 0
        with self._lock:
            for _ in range(max(1, int(epochs))):
                chars, loss = self._train_sequence(
                    text, topic, lr=rate, weight_decay=weight_decay
                )
                total += loss
                count += chars
            self.stats["trained_chars"] = int(self.stats.get("trained_chars") or 0) + count
            self.stats["epochs"] = int(self.stats.get("epochs") or 0) + max(
                1, int(epochs)
            )
            if count:
                self.stats["last_loss"] = round(total / count, 6)
        return total / count if count else 0.0

    def train_pairs(
        self,
        pairs: Iterable[tuple[str, str]],
        *,
        epochs: int = 1,
        lr: float | None = None,
    ) -> float:
        rows = [
            (_normalise_text(str(user)), _normalise_text(str(reply)))
            for user, reply in pairs
        ]
        rows = [(user, reply) for user, reply in rows if user and reply]
        if not rows:
            return 0.0
        losses: list[float] = []
        for _ in range(max(1, int(epochs))):
            order = list(rows)
            self.rng.shuffle(order)
            for prompt, answer in order:
                topic = self.topic_vector(prompt)
                # Keep the trailing newline: the model must learn the boundary.
                text = prompt + "\n" + answer + "\n"
                losses.append(self._train_raw(text, topic, epochs=1, lr=lr))
        return sum(losses) / len(losses) if losses else 0.0

    # ------------------------------------------------------------- generation
    def generate(
        self,
        prompt: str,
        *,
        self_context: str = "",
        seed: int | None = None,
        max_chars: int = 160,
        temperature: float = 0.8,
        stop: str = "\n",
    ) -> tuple[str, dict[str, Any]]:
        prompt = _normalise_text(prompt)
        self.ensure(prompt)
        topic = self.topic_vector(prompt + " " + str(self_context or ""))
        text = prompt + "\n"
        self.ensure(text)
        rng = random.Random(seed) if seed is not None else random.Random()
        output: list[str] = []
        confidences: list[float] = []
        with self._lock:
            for _ in range(max(1, int(max_chars))):
                window = text[-self.context :]
                probabilities, _ = self._forward(window, topic)
                adjusted: list[float] = []
                total = 0.0
                for index, probability in enumerate(probabilities):
                    ch = self.chars[index]
                    if index in {UNK, EOS} or (ord(ch) < 32 and ch != "\n"):
                        adjusted.append(0.0)
                        continue
                    value = probability ** (1.0 / max(0.2, temperature))
                    adjusted.append(value)
                    total += value
                if total <= 0.0:
                    break
                threshold = rng.random() * total
                cumulative = 0.0
                chosen = len(adjusted) - 1
                for index, value in enumerate(adjusted):
                    cumulative += value
                    if cumulative >= threshold:
                        chosen = index
                        break
                ch = self.chars[chosen]
                confidence = adjusted[chosen] / total
                if ch == stop:
                    break
                output.append(ch)
                text += ch
                confidences.append(confidence)
            self.stats["turns"] = int(self.stats.get("turns") or 0) + 1
        reply = "".join(output).strip()
        return reply, {
            "confidence": round(
                sum(confidences) / len(confidences) if confidences else 0.0, 4
            ),
            "chars": len(output),
            "temperature": temperature,
        }

    def understanding(self, text: str) -> float:
        text = str(text or "")
        if not text:
            return 0.0
        known = sum(1 for ch in text if ch in self.stoi)
        return known / len(text)

    # ------------------------------------------------------------ serialisation
    def params(self) -> int:
        return (
            len(self.orders) * self.buckets * self.hidden
            + self.hidden
            + self.hidden * self.topic_dim
            + len(self.chars) * self.hidden
            + len(self.chars)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "orders": list(self.orders),
            "buckets": self.buckets,
            "hidden": self.hidden,
            "topic_dim": self.topic_dim,
            "lr": self.lr,
            "chars": "".join(self.chars),
            "emb": self.emb,
            "b1": self.b1,
            "Wc": self.Wc,
            "Wo": self.Wo,
            "bo": self.bo,
            "stats": dict(self.stats),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CharLanguageModel":
        model = cls(
            orders=payload.get("orders") or (1, 2, 3, 4),
            buckets=int(payload.get("buckets") or 48),
            hidden=int(payload.get("hidden") or 16),
            topic_dim=int(payload.get("topic_dim") or 24),
            lr=float(payload.get("lr") or 0.15),
        )
        chars = list(str(payload.get("chars") or ""))
        if len(chars) < 2:
            chars = [PAD, "\x01"]
        model.chars = chars
        model.stoi = {ch: index for index, ch in enumerate(chars)}
        model.emb = payload.get("emb") or model.emb
        model.b1 = list(payload.get("b1") or model.b1)
        model.Wc = payload.get("Wc") or model.Wc
        model.Wo = payload.get("Wo") or model.Wo
        model.bo = list(payload.get("bo") or model.bo)
        model.stats = {**model.stats, **(payload.get("stats") or {})}
        model._repair()
        return model

    def _repair(self) -> None:
        if len(self.b1) != self.hidden:
            self.b1 = (self.b1 + [0.0] * self.hidden)[: self.hidden]
        while len(self.emb) < len(self.orders):
            self.emb.append(
                [[0.0] * self.hidden for _ in range(self.buckets)]
            )
        self.emb = self.emb[: len(self.orders)]
        for position in range(len(self.orders)):
            table = self.emb[position]
            while len(table) < self.buckets:
                table.append([0.0] * self.hidden)
            for row in table:
                if len(row) != self.hidden:
                    row[:] = (row + [0.0] * self.hidden)[: self.hidden]
        for row in self.Wc:
            if len(row) != self.topic_dim:
                row[:] = (row + [0.0] * self.topic_dim)[: self.topic_dim]
        while len(self.Wo) < len(self.chars):
            self.Wo.append([0.0] * self.hidden)
        self.Wo = self.Wo[: len(self.chars)]
        for row in self.Wo:
            if len(row) != self.hidden:
                row[:] = (row + [0.0] * self.hidden)[: self.hidden]
        if len(self.bo) != len(self.chars):
            self.bo = (self.bo + [0.0] * len(self.chars))[: len(self.chars)]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8"
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "CharLanguageModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    def status(self) -> dict[str, Any]:
        return {
            "chars": len(self.chars),
            "params": self.params(),
            "orders": list(self.orders),
            "buckets": self.buckets,
            "hidden": self.hidden,
            "topic_dim": self.topic_dim,
            "trained_chars": int(self.stats.get("trained_chars") or 0),
            "epochs": int(self.stats.get("epochs") or 0),
            "last_loss": self.stats.get("last_loss"),
            "turns": int(self.stats.get("turns") or 0),
        }


# ---------------------------------------------------------------------------
# Dialogue corpus
# ---------------------------------------------------------------------------
class DialogueStore:
    """Append-only dialogue log. Only human/teacher text is training data.

    A bot reply becomes training data only when a human accepts it (or when a
    stronger external teacher produced it). This is the practical guard against
    training on the model's own unverified output.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = Path(settings.chat_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "dialogue.jsonl"
        self._lock = threading.RLock()

    def append(
        self,
        user: str,
        reply: str,
        *,
        source: str = "bot",
        accepted: bool = False,
        unknown: bool = False,
    ) -> dict[str, Any]:
        entry = {
            "ts": time.time(),
            "user": str(user)[:2000],
            "reply": str(reply)[:2000],
            "source": source,
            "accepted": bool(accepted),
            "unknown": bool(unknown),
        }
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def entries(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self._lock:
            try:
                with self.path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        try:
                            rows.append(json.loads(line))
                        except ValueError:
                            continue
            except OSError:
                return []
        return rows[-max(0, int(limit)) :]

    def history(self, limit: int = 40) -> list[dict[str, Any]]:
        return self.entries(limit)

    def pairs(self) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = list(SEED_DIALOGUE)
        for entry in self.entries(limit=100000):
            if entry.get("source") == "teacher" or entry.get("accepted"):
                user = str(entry.get("user") or "")
                reply = str(entry.get("reply") or "")
                if user and reply:
                    rows.append((user, reply))
        return rows

    def user_texts(self, limit: int = 10000) -> list[str]:
        return [
            str(entry.get("user") or "")
            for entry in self.entries(limit=limit)
            if entry.get("user")
        ]

    def accept_last(self) -> dict[str, Any] | None:
        with self._lock:
            if not self.path.exists():
                return None
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return None
            for index in range(len(lines) - 1, -1, -1):
                try:
                    entry = json.loads(lines[index])
                except ValueError:
                    continue
                if entry.get("source") == "teacher" or entry.get("accepted"):
                    continue
                entry["accepted"] = True
                lines[index] = json.dumps(entry, ensure_ascii=False)
                self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return entry
        return None

    def turn_count(self) -> int:
        return len(self.entries(limit=100000))


class DialogueTeacher:
    """External, advisory language teacher (local Ollama).

    It only produces text for the dialogue model. It never selects or executes
    actions; the sandbox policy remains the only authority for behaviour.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.url = settings.ollama_url
        self.model = settings.ollama_model
        self.timeout = min(60.0, float(settings.llm_audit_timeout))

    def available(self) -> bool:
        return bool(self.settings.enable_dialogue_teacher)

    def answer(self, message: str, self_context: str = "") -> str | None:
        if not self.available():
            return None
        system = (
            "Ты — учитель языка для цифрового организма по имени Двенадцать. "
            "Отвечай на сообщение одним или двумя короткими простыми предложениями "
            "по-русски. Только текст ответа, без пояснений и без JSON."
        )
        prompt = (
            (f"Контекст самосознания: {self_context}\n\n" if self_context else "")
            + f"Человек: {message}\nДвенадцать:"
        )
        body = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 120},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url.rstrip("/") + "/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return None
        text = _normalise_text(str(payload.get("response") or ""))
        return text or None


# ---------------------------------------------------------------------------
# Chat service
# ---------------------------------------------------------------------------
class ChatService:
    """Closed conversation loop: reply, teach, learn, reflect, persist."""

    def __init__(
        self,
        settings: Settings,
        *,
        self_model: Any | None = None,
        store: DialogueStore | None = None,
        teacher: Any | None = None,
        model: CharLanguageModel | None = None,
        lazy: bool = False,
    ) -> None:
        from .self_model import SelfModel

        self.settings = settings
        self.self_model = self_model or SelfModel(settings)
        self.store = store or DialogueStore(settings)
        self.teacher = teacher
        self.root = Path(settings.language_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.model_path = self.root / "model.json"
        self.model = model or self._load_or_create()
        self._ready = bool(
            model is not None
            or (self.model_path.exists() and int(self.model.stats.get("trained_chars") or 0) > 0)
        )
        self._ready_lock = threading.Lock()
        if not self._ready and not lazy:
            self.warmup()

    def _load_or_create(self) -> CharLanguageModel:
        if self.model_path.exists():
            try:
                return CharLanguageModel.load(self.model_path)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return CharLanguageModel(
            buckets=max(8, self.settings.language_buckets),
            hidden=max(4, self.settings.language_hidden),
            topic_dim=max(4, self.settings.language_topic_dim),
            lr=float(self.settings.language_lr),
        )

    def warmup(self) -> dict[str, Any]:
        with self._ready_lock:
            if self._ready:
                return {"ok": True, "trained": 0}
            epochs = max(1, int(self.settings.language_warmup_epochs))
            pairs = self._training_pairs()
            loss = self.model.train_pairs(pairs, epochs=epochs)
            for text in self.store.user_texts(limit=200):
                if text:
                    self.model.train_text(text, epochs=1)
            self.model.save(self.model_path)
            self._ready = True
            return {"ok": True, "trained": len(pairs), "loss": round(loss, 6)}

    def _training_pairs(self) -> list[tuple[str, str]]:
        seed_set = set(SEED_DIALOGUE)
        extras = [pair for pair in self.store.pairs() if pair not in seed_set]
        return list(SEED_DIALOGUE) + extras[-60:]

    def train_seed(self, *, epochs: int = 10) -> dict[str, Any]:
        """Explicitly retrain on the seed corpus plus vetted dialogue."""
        with self._ready_lock:
            pairs = self._training_pairs()
            loss = self.model.train_pairs(pairs, epochs=max(1, int(epochs)))
            for text in self.store.user_texts(limit=200):
                if text:
                    self.model.train_text(text, epochs=1)
            self.model.save(self.model_path)
            self._ready = True
            return {
                "ok": True,
                "pairs": len(pairs),
                "loss": round(loss, 6),
                "language": self.model.status(),
            }

    def _ensure_ready(self) -> None:
        if not self._ready:
            self.warmup()

    # ------------------------------------------------------------------- chat
    def chat(
        self,
        message: str,
        *,
        learn: bool = True,
        teach: bool | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        self._ensure_ready()
        message = _normalise_text(message)
        if not message:
            raise ValueError("empty message")
        teach = (
            bool(self.teacher is not None or self.settings.enable_dialogue_teacher)
            if teach is None
            else bool(teach)
        )
        self_context = self.self_model.context_text()
        understanding = self.model.understanding(message)
        reply, meta = self.model.generate(
            message,
            self_context=self_context,
            seed=seed,
            max_chars=max(16, int(self.settings.language_max_reply)),
        )
        unknown = (
            understanding < 0.75
            or meta["confidence"] < self.settings.language_confidence
            or not reply.strip()
        )
        teacher_used = False
        if unknown and teach:
            teacher = self.teacher
            if teacher is None and self.settings.enable_dialogue_teacher:
                teacher = DialogueTeacher(self.settings)
            if teacher is not None:
                answer = teacher.answer(message, self_context)
                if answer:
                    reply = answer
                    teacher_used = True
                    unknown = False
        if not reply.strip():
            reply = "я пока не понимаю. объясни проще, и я запомню."
            unknown = True

        trained = False
        if learn:
            # Human text is always real teacher data. A teacher answer is
            # external teacher data. An unaccepted self-reply is never used.
            self.model.train_text(message, epochs=1)
            if teacher_used:
                self.model.train_pairs([(message, reply)], epochs=1)
            self.model.save(self.model_path)
            trained = True

        self.store.append(
            message,
            reply,
            source="teacher" if teacher_used else "bot",
            accepted=False,
            unknown=unknown,
        )
        self.self_model.observe_turn(
            message, reply, teacher=teacher_used, unknown=unknown
        )
        return {
            "ok": True,
            "reply": reply,
            "unknown": unknown,
            "teacher_used": teacher_used,
            "trained": trained,
            "understanding": round(understanding, 4),
            "confidence": meta["confidence"],
            "language": self.model.status(),
            "turns": self.store.turn_count(),
            "self": self.self_model.status(),
        }

    def accept_last(self, *, learn: bool = True) -> dict[str, Any]:
        entry = self.store.accept_last()
        if entry is None:
            return {"ok": False, "reason": "no unaccepted reply"}
        trained = False
        if learn:
            self.model.train_pairs(
                [(str(entry.get("user") or ""), str(entry.get("reply") or ""))],
                epochs=1,
            )
            self.model.save(self.model_path)
            trained = True
        return {"ok": True, "accepted": entry, "trained": trained}

    def learn_text(self, text: str, *, epochs: int = 1) -> dict[str, Any]:
        self._ensure_ready()
        loss = self.model.train_text(text, epochs=epochs)
        self.model.save(self.model_path)
        return {"ok": True, "loss": round(loss, 6), "language": self.model.status()}

    def status(self) -> dict[str, Any]:
        self._ensure_ready()
        return {
            "ok": True,
            "language": self.model.status(),
            "turns": self.store.turn_count(),
            "teacher": bool(self.settings.enable_dialogue_teacher),
            "self": self.self_model.status(),
        }

    def snapshot(self) -> dict[str, Any]:
        """Status without warming up or training the model."""
        trained = self._ready and int(self.model.stats.get("trained_chars") or 0) > 0
        return {
            "ok": True,
            "language": self.model.status() if trained else None,
            "trained": trained,
            "turns": self.store.turn_count(),
            "teacher": bool(self.settings.enable_dialogue_teacher),
            "self": self.self_model.status(),
        }

    def history(self, limit: int = 40) -> dict[str, Any]:
        return {
            "ok": True,
            "turns": self.store.turn_count(),
            "entries": self.store.history(limit),
        }
