"""Три агента для создания короткого сценария через Yandex AI Studio."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
CRITERIA = {
    "characters": "Персонажи последовательно ведут себя согласно описаниям и целям",
    "dramatic_arc": "Есть ясный конфликт, развитие и осмысленная развязка",
    "dialogue": "Реплики звучат естественно и различаются по голосам персонажей",
    "brevity": "Сценарий короткий, сцены нужны сюжету, нет лишних повторов",
    "clarity": "Действия и переходы понятны, сценарий можно разыграть или снять",
}
MAX_REVISIONS = 2
PASS_AVERAGE = 7
MIN_CRITERION = 5


def load_dotenv() -> None:
    """Загрузить простые KEY=VALUE строки из .env, не перезаписывая окружение."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("\"'")
        os.environ.setdefault(key.strip(), value)


def ask(label: str, *, multiline: bool = False) -> str:
    print(f"\n{label}")
    if not multiline:
        while True:
            value = input("> ").strip()
            if value:
                return value
            print("Это поле нужно заполнить.")

    print("(Введите текст; для завершения введите отдельной строкой END)")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    value = "\n".join(lines).strip()
    if not value:
        raise ValueError(f"Поле «{label}» не может быть пустым.")
    return value


def call_model(system: str, user: str, *, json_mode: bool = False) -> str:
    api_key = os.getenv("YANDEX_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Не найден YANDEX_API_KEY. Добавьте ключ в .env по образцу .env.example.")

    folder_id = os.getenv("YANDEX_FOLDER_ID", "").strip()
    if not folder_id:
        raise RuntimeError("Не найден YANDEX_FOLDER_ID. Укажите ID каталога Yandex Cloud в .env.")

    model = os.getenv("YANDEX_MODEL", "yandexgpt-5.1").strip()
    payload: dict[str, Any] = {
        "model": f"gpt://{folder_id}/{model}",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.7,
        "max_tokens": 8192,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    request = urllib.request.Request(
        "https://ai.api.cloud.yandex.net/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Api-Key {api_key}",
            "OpenAI-Project": folder_id,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    response_body: bytes | None = None
    max_attempts = 3
    retryable_statuses = {429, 500, 502, 503, 504}
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                response_body = response.read()
            break
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")[:1200]
            error.close()
            if error.code in retryable_statuses and attempt < max_attempts - 1:
                retry_after = error.headers.get("Retry-After") if error.headers else None
                try:
                    delay = min(30, max(1, int(retry_after))) if retry_after else 2 ** (attempt + 1)
                except ValueError:
                    delay = 2 ** (attempt + 1)
                print(
                    f"Временная ошибка API (HTTP {error.code}). Повтор через {delay} сек. "
                    f"(попытка {attempt + 2}/{max_attempts})…",
                    flush=True,
                )
                time.sleep(delay)
                continue
            if error.code in retryable_statuses:
                raise RuntimeError(
                    f"Yandex AI Studio вернула HTTP {error.code} после трёх попыток. "
                    "Подождите немного и запустите сценарий снова. "
                    f"Ответ API: {details}"
                ) from error
            raise RuntimeError(f"API вернул HTTP {error.code}: {details}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Не удалось подключиться к API: {error.reason}") from error
        except TimeoutError as error:
            raise RuntimeError("Yandex AI Studio не ответила за отведённое время. Попробуйте позже.") from error

    if response_body is None:
        raise RuntimeError("Yandex AI Studio не вернула ответ после повторных попыток.")
    try:
        result = json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("Yandex AI Studio вернула некорректный JSON-ответ.") from error

    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError("Yandex AI Studio вернула ответ в неожиданном формате.") from error
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Yandex AI Studio вернула пустой ответ.")
    return content.strip()


def clean_script(text: str) -> str:
    text = re.sub(r"^\s*```(?:markdown|md|text)?\s*", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s*```\s*$", "", text).strip()


def parse_review(raw: str) -> dict[str, Any]:
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        review = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("Критик вернул невалидный JSON. Попробуйте запустить программу ещё раз.") from error

    scores = review.get("scores")
    if not isinstance(scores, dict):
        raise RuntimeError("В отзыве критика нет объекта scores.")
    normalized: dict[str, int] = {}
    for key in CRITERIA:
        raw_score = scores.get(key)
        try:
            if isinstance(raw_score, bool):
                raise ValueError
            score = int(raw_score)
            if isinstance(raw_score, float) and not raw_score.is_integer():
                raise ValueError
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"В отзыве критика отсутствует оценка {key}.") from error
        if not 0 <= score <= 10:
            raise RuntimeError(f"Оценка критика {key} должна быть от 0 до 10.")
        normalized[key] = score
    review["scores"] = normalized
    review["average"] = sum(normalized.values()) / len(normalized)
    review["approved"] = review["average"] >= PASS_AVERAGE and min(normalized.values()) >= MIN_CRITERION
    return review


def make_writer_prompt(brief: str, previous: str | None, review: dict[str, Any] | None) -> str:
    text = f"ЗАДАНИЕ И ПЕРСОНАЖИ\n{brief}\n\n"
    if previous and review:
        text += (
            "ПРЕДЫДУЩИЙ ВАРИАНТ\n"
            f"{previous}\n\nОТЗЫВ КРИТИКА\n{review.get('feedback', '')}\n\n"
            "Перепиши сценарий, устранив замечания. Сохрани удачные решения и требования задания."
        )
    else:
        text += "Напиши первый вариант сценария."
    return text


def format_review(review: dict[str, Any]) -> str:
    lines = [f"Средняя оценка: {review['average']:.1f}/10"]
    for key, description in CRITERIA.items():
        lines.append(f"- {description}: {review['scores'][key]}/10")
    lines.extend(["", "Комментарий критика:", str(review.get("feedback", "Нет комментария."))])
    lines.append("Статус: принят" if review["approved"] else "Статус: нужна доработка")
    return "\n".join(lines)


def run_chain(brief: str) -> tuple[str, list[dict[str, Any]]]:
    writer_system = (
        "Ты сценарист коротких сцен. Строй ясное действие с конфликтом, развитием и развязкой. "
        "Соблюдай заданных персонажей и формат. Пиши только текст сценария, без пояснений о своей работе."
    )
    role_system = (
        "Ты актёр-ролевик и редактор диалогов. По очереди входи в роли всех персонажей, "
        "передавай разные словарь, ритм, цели и эмоциональные реакции согласно описаниям. "
        "Улучши реплики и естественность поведения, сохрани сюжет, причинно-следственные связи, "
        "сценические указания и краткость. Не добавляй новых персонажей. Выведи только сценарий."
    )
    critic_system = (
        "Ты строгий, но конструктивный критик коротких сценариев. Оцени текст по пяти критериям "
        "от 0 до 10: characters, dramatic_arc, dialogue, brevity, clarity. Выставляй оценки по тексту. "
        "Считай исходное задание обязательным списком требований: проверь цели и действия каждого героя, "
        "связность развязки и явно заданную длину. Не считай требование выполненным только потому, "
        "что оно повторено в сценарии. Если важная цель персонажа не показана или сюжетный вопрос "
        "оставлен без ответа, снижай соответствующие оценки и назови это в feedback. "
        "Если объём заметно меньше или больше заданного, снижай brevity. Не одобряй сценарий, "
        "если по тексту не выполнены пороговые условия. "
        "В feedback дай конкретные замечания и предложи, что исправить. Верни только JSON: "
        '{"scores":{"characters":0,"dramatic_arc":0,"dialogue":0,"brevity":0,"clarity":0},'
        '"feedback":"..."}. Не добавляй иных полей или текста.'
    )

    previous: str | None = None
    last_review: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    best_script = ""
    best_rank = (-1.0, -1)

    for attempt in range(MAX_REVISIONS + 1):
        label = "первый вариант" if attempt == 0 else f"доработка {attempt}/{MAX_REVISIONS}"
        print(f"\n[{label}] Сценарист пишет…")
        draft = clean_script(call_model(writer_system, make_writer_prompt(brief, previous, last_review)))

        print("Ролевик проходит по персонажам и диалогам…")
        performed = clean_script(call_model(role_system, f"Задание и персонажи:\n{brief}\n\nСценарий:\n{draft}"))

        print("Критик оценивает сценарий…")
        review_prompt = (
            f"Критерии и порог: среднее не ниже {PASS_AVERAGE}/10; ни один критерий не ниже {MIN_CRITERION}/10.\n\n"
            f"Задание и персонажи:\n{brief}\n\nСценарий:\n{performed}"
        )
        review = parse_review(call_model(critic_system, review_prompt, json_mode=True))
        history.append({"script": performed, "review": review, "attempt": attempt})
        rank = (review["average"], min(review["scores"].values()))
        if rank > best_rank:
            best_rank, best_script = rank, performed
        print(format_review(review))
        if review["approved"]:
            return performed, history
        previous, last_review = performed, review

    return best_script, history


def save_result(script: str, history: list[dict[str, Any]], brief: str) -> Path:
    output_dir = ROOT / "scenarios"
    output_dir.mkdir(exist_ok=True)
    path = output_dir / f"scenario_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.md"
    sections = ["# Сценарий", "", script, "", "---", "", "# Оценки критика", ""]
    for item in history:
        sections.extend([f"## Вариант {item['attempt'] + 1}", "", format_review(item["review"]), ""])
    sections.extend(["---", "", "# Исходное задание", "", brief, ""])
    path.write_text("\n".join(sections), encoding="utf-8")
    return path


def main() -> int:
    load_dotenv()
    if not os.getenv("YANDEX_API_KEY", "").strip():
        print("Нет YANDEX_API_KEY. Скопируйте .env.example в .env и укажите свой ключ.", file=sys.stderr)
        return 2
    if not os.getenv("YANDEX_FOLDER_ID", "").strip():
        print("Нет YANDEX_FOLDER_ID. Укажите ID каталога Yandex Cloud в .env.", file=sys.stderr)
        return 2

    print("=== Агент-драматург ===")
    try:
        premise = ask("Идея или завязка сценария:")
        characters = ask("Персонажи: каждый с новой строки — имя, цель, характер и манера речи.", multiline=True)
        genre = ask("Жанр / настроение:")
        length = ask("Желаемая длина (например, 2–3 минуты или около 500 слов):")
        brief = (
            f"Завязка: {premise}\n\nПерсонажи:\n{characters}\n\n"
            f"Жанр и настроение: {genre}\nЖелаемая длина: {length}\n"
            "Пиши на русском языке."
        )
        script, history = run_chain(brief)
        path = save_result(script, history, brief)
        print(f"\nГотово. Сценарий и оценки сохранены: {path}")
        if not history[-1]["review"]["approved"]:
            print("После двух доработок порог не достигнут; сохранён вариант с лучшей оценкой.")
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\nОстановлено.")
        return 130
    except (RuntimeError, ValueError) as error:
        print(f"\nОшибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
