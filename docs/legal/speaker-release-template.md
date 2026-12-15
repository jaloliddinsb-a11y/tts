---
title: Speaker release template
description: Consent and release form for recorded voices - English and Russian templates with a Tajik placeholder, for lawyer review before any recording.
---

# Speaker release template

Every recorded voice in MultiVoice needs a signed release form **before**
recording, and the consent terms must allow the intended release license
([data strategy](../explanation/data-strategy.md),
[CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)).
This page is the template for studio and volunteer recordings, including
the [pilot voice](../how-to/record-a-pilot-voice.md).

!!! warning "Requires review by a qualified lawyer — not legal advice"

    This template is a drafting starting point, not legal advice, and it
    is not a valid agreement on its own. A qualified lawyer in the
    relevant jurisdiction must review and adapt it before anyone signs
    it: voice recordings are biometric personal data, and the rules on
    consent, revocation, minors, and cross-border transfer differ by
    country. Do not record against an unreviewed form.

The English text is the source of truth; the Russian text below is a
translation for the speaker's convenience. The
[Tajik version](#tajik-version) is a placeholder until a native speaker
and the lawyer produce it. If the speaker reads none of these languages,
provide a qualified interpreter and record that fact on the form.

## How to use it

1. Copy the template for the speaker's language into a document, fill
   every blank, and delete nothing: an unfilled blank is an unresolved
   term, not a permission.
2. Have the lawyer confirm the grant of rights covers the intended
   release license for both the recordings and the model weights, and
   that the revocation clause says plainly what can and cannot be
   undone.
3. Explain the form to the speaker in their language, answer questions,
   and give them time to read it. Consent is not valid under pressure.
4. Sign **before** the first session. Keep the signed form with the
   session directory (`recordings/<speaker>/<session>/`) and reference it
   from the dataset's [datasheet](../data/datasheet-template.md) and its
   row in [data sources](../data/sources.md).
5. Use the same speaker label on the form and in the recorder's
   `--speaker` option, so takes, sidecars, and consent evidence refer to
   one person.

## What the form must settle

The lawyer and the project owner decide these before signing; the
template leaves them blank on purpose:

- **Who the counterparty is** — the legal entity or individual operating
  the recording, not "the project".
- **Scope of use** — training and adapting TTS models, synthesizing new
  speech in this voice, publishing the recordings, and commercial use.
- **Licenses** — the license of the released recordings and of the model
  weights (the [MultiVoice Model License](https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md) carries
  use-based restrictions). Consent must permit both.
- **Preset or private** — whether this voice becomes a public preset
  voice or stays a private, owner-only voice.
- **Compensation** — amount and schedule, or an explicit statement that
  the participation is unpaid.
- **Revocation** — how to revoke, what is deleted, and the honest limit:
  models already trained and artifacts already published cannot be
  recalled or "untrained".
- **Retention and access** — where the recordings and consent evidence
  live, who can access them, and for how long.
- **Governing law and venue**, and whether a guardian must sign for a
  minor.

## English template

```text
MULTIVOICE SPEAKER RELEASE AND CONSENT FORM
Version: ____ (form revision)   Date: ____

1. PARTIES
   Speaker (full legal name): ____________________________________
   Date of birth: ____   Nationality / residence: ________________
   Contact (email, phone, address): ______________________________
   Identity document (type and number, if required): _____________
   Operator (legal name and address): ____________________________
   ("the Operator", acting for the MultiVoice project)

2. THE RECORDINGS
   The Speaker will read aloud prepared Tajik sentences in studio
   sessions. Planned total duration: ____ hours. Session dates and
   location: ______________________________________________________
   Each take is stored as 48 kHz / 24-bit / mono PCM WAV with a JSON
   metadata sidecar (prompt text, timestamps, microphone, interface,
   room, quality report), plus a session manifest and progress file.
   The prompt texts and their licenses are listed in the project's
   prompt set. "Recordings" means these audio files, their metadata,
   and any segments or derivatives of them.

3. GRANT OF RIGHTS
   The Speaker grants the Operator a worldwide, non-exclusive,
   royalty-free license, for the term in clause 9, to:
   (a) record, store, copy, edit, segment, and otherwise process the
       Recordings;
   (b) use the Recordings to train, fine-tune, adapt, and evaluate
       text-to-speech and related speech models, including models that
       can synthesize speech in the Speaker's voice;
   (c) synthesize new speech in the Speaker's voice and use, publish,
       and distribute that synthesized audio;
   (d) publish and distribute the Recordings, and the weights of models
       trained on them, under the licenses in clause 4;
   (e) use the Speaker's name and likeness as agreed in clause 6.
   The Speaker may revoke this grant as set out in clause 7.

4. LICENSES
   Recordings, if published, are released under: ___________________
   Model weights trained on the Recordings are released under:
   __________________ (MultiVoice Model License, which includes
   use-based restrictions: no impersonation without consent, no fraud,
   no disinformation presented as real speech).
   The Speaker confirms these uses are permitted, including commercial
   use by the Operator and by downstream recipients.

5. VOICE USE AND SAFEGUARDS
   This voice will be used as (choose one):
   [ ] a public preset voice of MultiVoice
   [ ] a private voice, available only to the Speaker
   The Operator will not use the Speaker's voice to impersonate the
   Speaker or any other person without separate documented consent, for
   fraud, or for disinformation presented as real speech. Synthesized
   output is watermarked for attribution. The Speaker understands that
   a watermark is an attribution aid, not protection: a determined
   attacker can remove it, and published audio cannot be recalled.

6. NAME, CREDIT, AND COMPENSATION
   The Speaker's name may be published with the voice: [ ] yes [ ] no
   Credit line, if any: ____________________________________________
   Compensation: ___________________________________________________
   (amount, currency, payment schedule, or "unpaid participation")
   Expenses reimbursed: ____________________________________________

7. REVOCATION AND DELETION
   The Speaker may revoke consent at any time by writing to:
   __________________ (contact). On revocation the Operator will,
   within ____ days: stop new recording and new training on the
   Recordings; delete the Recordings and consent evidence from its
   stores, except copies it must keep by law; and remove the voice from
   its hosted services.
   The Speaker understands and accepts that revocation cannot undo
   training already completed: model weights already trained, and
   recordings or audio already published, cannot be recalled, and
   third-party copies are outside the Operator's control. The Operator
   will state this limit plainly before signature.

8. PERSONAL DATA AND RETENTION
   The Speaker's voice recordings are biometric personal data. Storage
   location and access: ____________________________________________
   Retention period for recordings and consent evidence: ___________
   The Speaker may request access, correction, and deletion of their
   personal data, subject to clause 7 and applicable law. Consent
   evidence (this form, and any consent audio with its hash and
   timestamp) is kept for the period above, encrypted and access-logged.

9. TERM, WARRANTIES, AND LAW
   Term of the grant: ______________________________________________
   The Speaker warrants that they are the person named above, have
   legal capacity to sign (a guardian signs for a minor where required),
   are not bound by a conflicting exclusive agreement, and that the
   Recordings will not infringe third-party rights.
   Governing law: ____________   Venue: ____________________________
   Guardian signature, if required: ________________________________

10. SIGNATURES
    Signed before any recording takes place.
    Speaker: ______________________   Date: ____   Place: ___________
    Operator representative: ______   Date: ____   Role: ____________
    Interpreter / witness, if any: _  Date: ____   Language: ________
    The Speaker received a copy of this form: [ ] yes
```

## Русская версия

Перевод английского текста; при расхождении толкования приоритет имеет
английская версия. Заполните все пропуски до подписания.

```text
ФОРМА СОГЛАСИЯ И РАЗРЕШЕНИЯ НА ЗАПИСЬ ГОЛОСА (MULTIVOICE)
Версия формы: ____   Дата: ____

1. СТОРОНЫ
   Диктор (полное имя): ____________________________________________
   Дата рождения: ____   Гражданство / место жительства: ___________
   Контакты (email, телефон, адрес): _______________________________
   Документ, удостоверяющий личность (вид и номер, если требуется):
   ________________________________________________________________
   Оператор (юридическое наименование и адрес): ____________________
   («Оператор», действующий в интересах проекта MultiVoice)

2. ЗАПИСИ
   Диктор читает вслух подготовленные таджикские предложения в
   студийных сессиях. Планируемая общая длительность: ____ часов.
   Даты и место сессий: ____________________________________________
   Каждый дубль сохраняется как WAV (PCM, 48 кГц / 24 бита / моно) с
   JSON-файлом метаданных (текст задания, время, микрофон, аудиоинтерфейс,
   помещение, отчёт о качестве), а также манифест сессии и файл
   прогресса. Тексты заданий и их лицензии перечислены в наборе
   заданий проекта. «Записи» — эти аудиофайлы, их метаданные, а также
   любые сегменты и производные материалы.

3. ПРЕДОСТАВЛЕНИЕ ПРАВ
   Диктор предоставляет Оператору всемирную неисключительную
   безвозмездную лицензию на срок по пункту 9:
   (a) записывать, хранить, копировать, редактировать, сегментировать
       и иным образом обрабатывать Записи;
   (b) использовать Записи для обучения, дообучения, адаптации и
       оценки моделей синтеза речи и связанных речевых моделей,
       включая модели, способные синтезировать речь голосом Диктора;
   (c) синтезировать новую речь голосом Диктора и использовать,
       публиковать и распространять этот синтезированный аудиоматериал;
   (d) публиковать и распространять Записи и веса моделей, обученных
       на них, на условиях лицензий по пункту 4;
   (e) использовать имя и образ Диктора согласно пункту 6.
   Диктор может отозвать согласие в порядке пункта 7.

4. ЛИЦЕНЗИИ
   Записи, если публикуются, распространяются под лицензией: _________
   Веса моделей, обученных на Записях, распространяются под лицензией:
   __________________ (MultiVoice Model License с ограничениями по
   использованию: запрет выдавать себя за другого без согласия,
   запрет мошенничества и дезинформации, выдаваемой за живую речь).
   Диктор подтверждает, что такие использования разрешены, включая
   коммерческое использование Оператором и последующими получателями.

5. ИСПОЛЬЗОВАНИЕ ГОЛОСА И ЗАЩИТНЫЕ МЕРЫ
   Голос будет использоваться как (выбрать одно):
   [ ] публичный пресетный голос MultiVoice
   [ ] приватный голос, доступный только Диктору
   Оператор не будет использовать голос Диктора для выдачи себя за
   Диктора или иное лицо без отдельного документированного согласия,
   для мошенничества или для дезинформации, выдаваемой за живую речь.
   Синтезированный вывод помечается водяным знаком для атрибуции.
   Диктор понимает, что водяной знак — средство атрибуции, а не
   защиты: мотивированный злоумышленник может его удалить, а
   опубликованное аудио нельзя отозвать.

6. ИМЯ, УКАЗАНИЕ АВТОРСТВА И ВОЗНАГРАЖДЕНИЕ
   Имя Диктора может публиковаться вместе с голосом: [ ] да [ ] нет
   Строка указания авторства, если есть: ___________________________
   Вознаграждение: _________________________________________________
   (сумма, валюта, график выплат либо «безвозмездное участие»)
   Возмещаемые расходы: ____________________________________________

7. ОТЗЫВ СОГЛАСИЯ И УДАЛЕНИЕ
   Диктор может отозвать согласие в любое время, написав по адресу:
   __________________ (контакт). При отзыве Оператор в течение ____
   дней: прекращает новые записи и новое обучение на Записях;
   удаляет Записи и доказательства согласия из своих хранилищ, кроме
   копий, которые обязан хранить по закону; убирает голос из своих
   размещённых сервисов.
   Диктор понимает и принимает, что отзыв не отменяет уже выполненное
   обучение: уже обученные веса моделей и уже опубликованные записи
   или аудио нельзя отозвать, а копии у третьих лиц находятся вне
   контроля Оператора. Оператор прямо разъясняет это ограничение до
   подписания.

8. ПЕРСОНАЛЬНЫЕ ДАННЫЕ И ХРАНЕНИЕ
   Записи голоса Диктора являются биометрическими персональными
   данными. Место хранения и доступ: _______________________________
   Срок хранения Записей и доказательств согласия: _________________
   Диктор вправе запрашивать доступ, исправление и удаление своих
   персональных данных с учётом пункта 7 и применимого права.
   Доказательства согласия (эта форма и любое аудио согласия с его
   хешем и отметкой времени) хранятся указанный срок, в зашифрованном
   виде и с журналированием доступа.

9. СРОК, ЗАВЕРЕНИЯ И ПРИМЕНИМОЕ ПРАВО
   Срок предоставления прав: _______________________________________
   Диктор заверяет, что является указанным лицом, обладает
   дееспособностью для подписания (за несовершеннолетнего при
   необходимости подписывает опекун), не связан конфликтующим
   исключительным договором и что Записи не нарушают прав третьих лиц.
   Применимое право: ____________   Подсудность: ___________________
   Подпись опекуна, если требуется: ________________________________

10. ПОДПИСИ
    Подписывается до начала любой записи.
    Диктор: ______________________   Дата: ____   Место: ___________
    Представитель Оператора: _____   Дата: ____   Должность: _______
    Переводчик / свидетель, если есть: _  Дата: ____   Язык: ________
    Диктор получил копию этой формы: [ ] да
```

## Tajik version

**Placeholder — not yet written.** A Tajik version is required before
recording speakers who read Tajik only. It must be prepared by a native
Tajik speaker and reviewed by the same qualified lawyer, then added here
as `speaker-release-template.tg.md` and linked from this page. Do not
machine-translate the form: policy text needs native review
([documentation guide](../contributing/documentation-guide.md)). Until
it exists, use a qualified interpreter, record the interpreter's name
and language on the signed form, and give the speaker a copy in a
language they read.

## Related pages

- [Record a pilot voice](../how-to/record-a-pilot-voice.md) — the
  recording procedure that requires this form.
- [Voice cloning and consent](../explanation/voice-cloning-and-consent.md)
  — the separate, stricter consent lifecycle for cloning a voice.
- [Data strategy](../explanation/data-strategy.md) — consent rules for
  every data source.
- [Datasheet template](../data/datasheet-template.md) — where the signed
  consent is recorded for each dataset.
