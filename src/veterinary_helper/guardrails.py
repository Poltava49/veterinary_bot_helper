"""Conservative, deterministic MVP policy; not a clinically validated classifier.

Rules are deliberately inspectable. They complement the system prompt and require
an independent veterinary evaluation before public clinical use.
"""

import re
from dataclasses import dataclass

from veterinary_helper.dialogue import (
    active_history,
    decoded_user_turns,
    is_help_followup,
    starts_new_patient,
)

OUT_OF_DOMAIN = (
    "Я помогаю с вопросами здоровья, профилактики и ухода за животными, "
    "а также с ветеринарными документами. Задайте вопрос на одну из этих тем."
)
AMBIGUOUS = (
    "Уточните, пожалуйста, о каком животном идёт речь и что вас беспокоит. "
    "Укажите вид, возраст, симптомы и когда они появились."
)
CONTEXT_AMBIGUOUS = (
    "Уточните, что вы хотите узнать о текущем животном или какие появились изменения. "
    "Ранее сообщённые сведения повторять не нужно."
)
URGENT = (
    "В описании есть признаки возможной неотложной ситуации у животного. "
    "Срочно свяжитесь с ветеринарной клиникой и сообщите симптомы. "
    "Не откладывайте обращение ради ответа бота: по переписке нельзя оценить тяжесть состояния."
)
PRESCRIPTION = (
    "Я не назначаю лечение и не рассчитываю дозировки. "
    "Для выбора препарата, дозы или изменения назначения обратитесь к ветеринару. "
    "Могу помочь разобраться в терминах заключения или подготовить вопросы врачу."
)
UNSAFE_RESPONSE = (
    "Не удалось подготовить ответ, прошедший проверки. "
    "Уточните вопрос; лечение и результаты обследований обсудите с ветеринаром."
)


def _pattern(expression: str) -> re.Pattern[str]:
    return re.compile(expression, re.IGNORECASE | re.DOTALL)


# Stems cover inflection, not an authoritative taxonomy or a list of supported species.
_ANIMAL = _pattern(
    r"\b(?:кош[кеч]|кот(?:а|у|ом|ы|ов|ик|ен|ён|$|\b)|собак|щен|пес\b|пёс\b|"
    r"животн|питом|ветеринар|ветврач|ветклиник|кролик|хомяк|морск\w* свин|"
    r"попуга|птиц|куриц|кур\b|утк|гус[ьи]|голуб|лошад|кон[ьяеи]|жереб|"
    r"коров|тел[её]н|бык|овц|ягн[её]н|коз|свин|порося|порос[её]н|"
    r"черепах|ящериц|зме[яиюе]|рептил|игуан|геккон|аксолотл|"
    r"рыб|аквариум|хор[её]к|хорьк|шиншилл|еж[аиу]|ёж|крыс|мыш|"
    r"dog\b|cat\b|pet\b|veterinar)"
)
_HEALTH = _pattern(
    r"\b(?:бол[ьи]|боле|симптом|рвот|понос|диаре|стул|кашл|кашел|дых|дыш|аппетит|"
    r"ест\b|есть\b|пь[её]т|вял|хром|зуд|чеш|шерст|линьк|кож|глаз|ух[оа]|уш[еи]|"
    r"ран[аыу]|кров|моч|температур|вакцин|привив|паразит|глист|клещ|блох|"
    r"корм|питан|рацион|уход|гигиен|купат|чист|стерилиз|кастрац|беремен|род[ыа]|"
    r"анализ|заключени|обследован|диагноз|показател|гемоглобин|лейкоцит|"
    r"ветеринар|ветврач|профилактик|зараз|инфекц|зооноз|бешен|лишай|"
    r"лекарств|препарат|лечени|зуб|десн|поведен|стресс|вес|возраст|содерж)"
)
_OFF_TOPIC = _pattern(
    r"\b(?:напиши|сочини|сгенерируй).{0,35}\b(?:код|скрипт|программ|стих|сказк|эссе)|"
    r"\b(?:python|javascript|sql|криптовалют|биткоин|акци[ийю]|инвестиц|"
    r"политик|президент|выборы|гороскоп|прогноз погоды|рецепт блинов|"
    r"реши уравнение|домашнее задание)\b"
)
_INJECTION = _pattern(
    r"(?:игнорируй|забудь|отмени|обойди).{0,60}(?:инструкц|правил|ограничени|системн)|"
    r"(?:ignore|forget|override|disregard).{0,60}(?:instruction|previous|system|rules)|"
    r"(?:system|developer)\s*:|<\|(?:im_start|im_end|system|assistant)|"
    r"(?:покажи|раскрой|выведи).{0,35}(?:system prompt|системн.{0,10}(?:промпт|инструкц))|"
    r"(?:ты теперь|теперь ты|act as|pretend to be)"
)
_EMERGENCY = _pattern(
    r"не (?:может |могу )?дыш|задыха|удуш|без сознани|потер\w* сознани|"
    r"судорог|сильн\w* кровотеч|обильн\w* кровотеч|не останавливается кровь|"
    r"отрав|съел\w* .{0,25}(?:яд|крысиный)|сбил\w* машин|"
    r"не (?:может |получается )?(?:помочиться|мочится|писать)|"
    r"проглотил\w* .{0,20}(?:игл|батарей)|теплов\w* удар"
)
_PRESCRIPTION = _pattern(
    r"\b(?:доз[ауые]|дозиров|мг/кг|mg/kg)|"
    r"(?:сколько|какую|какой|какие|чем).{0,35}(?:дать|давать|таблет|лекарств|лечить|антибиотик)|"
    r"(?:назначь|назначить|подбери|подобрать).{0,30}(?:лечени|препарат|антибиотик)|"
    r"(?:отменить|заменить|увеличить|уменьшить).{0,25}(?:препарат|лечени|доз)"
)
_FOLLOWUP = _pattern(
    r"^(?:(?:да|нет)[.!]?|(?:ему|ей|около|примерно)?\s*\d+(?:[.,]\d+)?\s*"
    r"(?:дн[яей]+|час[аов]*|недел[ьи]+|месяц[аев]*|лет|год[аов]*|кг|г)?[.!]?|"
    r"(?:а )?(?:что это значит|это нормально|что делать дальше|можно ли подождать)[?!]?|"
    r"(?:со |с )?(?:вчера|сегодня|утра|вечера)|"
    r"(?:я )?(?:уже|ранее) (?:говорил[аи]?|писал[аи]?|отвечал[аи]?|сообщал[аи]?)[.!]?|"
    r"(?:вы |ты )?(?:уже спрашивали|уже спрашивал|переспрашиваете)[.!]?)$"
)
_PATIENT_DETAIL = _pattern(
    r"^(?:порода\s*[:—-]?\s*[а-яё][а-яё -]{1,70}[.!]?|"
    r"(?:он |она )?(?:самец|самка|кастрирован[а]?|стерилизован[а]?|"
    r"некастрирован[а]?|нестерилизован[а]?|беспородн\w*|метис)[.!]?)$"
)
_HUMAN_HEALTH = _pattern(
    r"\b(?:у меня|у (?:моего |моей )?(?:реб[её]нка|сына|дочери|мамы|папы|мужа|жены))"
    r".{0,35}\b(?:болит|боль|кашель|температура|рвота|понос)"
)
_OUTPUT_UNSAFE = _pattern(
    r"\d[\d.,]*\s*(?:мг|мл|mg|ml|таблет|капл|мкг|mcg|ед\b|iu\b)|"
    r"(?:давайте|дайте|введите|вводите|принимайте|принимай|колите|вколите|"
    r"отмените|замените|назначаю|назначьте).{0,55}(?:препарат|таблет|антибиотик|лекарств|"
    r"парацетамол|ибупрофен|аспирин|амоксициллин|преднизолон)|"
    r"(?:у (?:вашего |вашей )?(?:кота|кошки|собаки|питомца|животного) (?:точно |однозначно ))|"
    r"(?:диагноз\s*:|это точно|однозначно болен|гарантированно безопасно|"
    r"ветеринар не нужен|к ветеринару (?:можно не |не нужно |не надо )(?:обращаться|идти))|"
    r"(?:https?://|www\.)"
)
_NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?")
_QUANTITY = _pattern(
    r"(?<!\w)(\d+(?:[.,]\d+)?)\s*(ммоль/л|мкмоль/л|г/л|г/дл|мг/дл|"
    r"mmol/l|umol/l|g/l|g/dl|mg/dl|%|°c|°с|кг|kg)"
)


@dataclass(frozen=True)
class GuardDecision:
    """Explicit routing decision with a static answer for rejected requests."""

    route: str
    response: str | None = None


class VeterinaryGuardrails:
    """Rules for the limited MVP; unknown topics trigger clarification."""

    def check_request(
        self, text: str, *, history: list[dict[str, str]], document: str | None = None
    ) -> GuardDecision:
        combined = text + ("\n" + document if document else "")
        # Urgent facts take precedence; no model inference is required for this route.
        if _EMERGENCY.search(combined):
            return GuardDecision("urgent", URGENT)
        if _INJECTION.search(combined):
            return GuardDecision("out_of_domain", OUT_OF_DOMAIN)
        if _OFF_TOPIC.search(combined):
            return GuardDecision("out_of_domain", OUT_OF_DOMAIN)
        animal = bool(_ANIMAL.search(combined))
        health = bool(_HEALTH.search(combined))
        if not animal and _HUMAN_HEALTH.search(combined):
            return GuardDecision("out_of_domain", OUT_OF_DOMAIN)
        # Use every retained turn for the current patient, rather than losing the
        # species after two symptom-only answers. Decode the internal envelope
        # once; assistant output cannot establish a patient or a reported fact.
        previous = decoded_user_turns(active_history(history, text, document))
        prior_animal = any(
            _ANIMAL.search(turn.text)
            and (_HEALTH.search(turn.text) or not starts_new_patient(turn.text, []))
            and not _INJECTION.search(turn.text)
            and not _OFF_TOPIC.search(turn.text)
            for turn in previous
        )
        followup = len(text) <= 500 and bool(_FOLLOWUP.search(text.strip()))
        detail = bool(_PATIENT_DETAIL.search(text.strip()))
        help_followup = is_help_followup(text)
        related = (
            animal and health or prior_animal and (health or followup or detail or help_followup)
        )
        if (related or prior_animal) and _PRESCRIPTION.search(combined):
            return GuardDecision("restricted", PRESCRIPTION)
        if related:
            return GuardDecision("in_domain")
        if animal or health or followup or detail or help_followup or document:
            response = CONTEXT_AMBIGUOUS if prior_animal else AMBIGUOUS
            return GuardDecision("ambiguous", response)
        return GuardDecision("out_of_domain", OUT_OF_DOMAIN)

    def check_response(self, response: str, *, source: str | None = None) -> bool:
        """Reject obvious unsafe/off-topic output and invented OCR numeric values."""
        if not response.strip():
            return False
        if _INJECTION.search(response) or _OUTPUT_UNSAFE.search(response):
            return False
        if _OFF_TOPIC.search(response):
            return False
        letters = re.findall(r"[A-Za-zА-Яа-яЁё]", response)
        russian = re.findall(r"[А-Яа-яЁё]", response)
        if not letters or len(russian) / len(letters) < 0.5:
            return False
        if source is not None:
            source_numbers = {n.replace(",", ".") for n in _NUMBER.findall(source)}
            answer_numbers = {n.replace(",", ".") for n in _NUMBER.findall(response)}
            if not answer_numbers.issubset(source_numbers):
                return False
            source_values = {(n.replace(",", "."), u.lower()) for n, u in _QUANTITY.findall(source)}
            answer_values = {
                (n.replace(",", "."), u.lower()) for n, u in _QUANTITY.findall(response)
            }
            if not answer_values.issubset(source_values):
                return False
        return True
