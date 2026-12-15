---
title: Speaker release template
description: Consent and release form for recorded voices - English and Russian templates with separate opt-in choices and a Tajik placeholder, for lawyer review before any recording.
---

# Speaker release template

Every recorded voice in MultiVoice needs a signed release form **before**
recording, and the consent terms must allow the intended release license
([data strategy](../explanation/data-strategy.md),
[CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)).
This page is the template for studio and volunteer recordings, including
the [pilot voice](../how-to/record-a-pilot-voice.md).

!!! warning "Template — requires review by a qualified lawyer before use"

    This is a template and a drafting starting point, not legal advice, and
    it is not a valid agreement on its own. A qualified lawyer in the
    relevant jurisdiction must review and adapt it, and reconcile the
    English and Russian texts, before anyone signs it. Voice recordings can
    be biometric or otherwise sensitive personal data, depending on how
    they are processed and on the applicable law, and the rules on consent,
    withdrawal, capacity, and cross-border transfer differ by country. Do
    not record against an unreviewed form.

The English text is the source of truth; the Russian text below is a
translation for the speaker's convenience. The
[Tajik version](#tajik-version) is a placeholder until a native speaker
and the lawyer produce it. If the speaker reads none of these languages,
provide a qualified interpreter and record that fact on the form.

**Only adults with legal capacity may record.** The form has no provision
for a guardian or any other person to sign for the speaker.

## How to use it

1. Copy the template for the speaker's language into a document, fill
   every blank, and delete nothing: an unfilled blank is an unresolved
   term, not a permission.
2. Have the lawyer confirm the grant of rights covers the intended
   release license for both the recordings and the model weights, and
   that the withdrawal clause says plainly what can and cannot be
   undone. Fill in the reviewed version of the
   [MultiVoice Model License](https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md);
   the repository marks it as a draft pending legal review, so do not
   cite it as final.
3. Explain the form to the speaker in their language, answer questions,
   and give them time to read it. Consent is not valid under pressure.
   Each choice in clause 3 is separate; a refusal must never be
   discouraged or cost the speaker anything beyond what clause 3 states.
4. Sign **before** the first session. Store the signed form **separately
   from the recordings**, in a restricted-access location owned by the
   named custodian, and never in the session directory, a public
   repository, an issue, or a pull request. Reference it from the
   dataset's [datasheet](../data/datasheet-template.md) and its row in
   [data sources](../data/sources.md) by the private consent id only.
5. Give the speaker a private consent id (for example `spk01`) and use it
   as the recorder's `--speaker` label. Session files, take names, and
   sidecars carry that id and no name, contact detail, or document
   number; only the restricted register links the id to the person and
   the signed form.

## What the form must settle

The lawyer and the project owner decide these before signing; the
template leaves them blank on purpose:

- **Who the counterparty is** — the legal entity or individual operating
  the recording, not "the project".
- **Separate choices** — whether the recordings may be used to train
  models, published as raw audio, released as downloadable model weights,
  used commercially, offered as a preset in MultiVoice Cloud, and
  credited by name. Each is its own yes or no, with its consequence
  stated.
- **Licenses** — the license of any released recordings and of the model
  weights. The [MultiVoice Model License](https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md)
  carries use-based restrictions and is a draft pending legal review;
  state the reviewed version.
- **Compensation** — amount and schedule, or an explicit statement that
  the participation is unpaid.
- **Withdrawal** — how to withdraw, what is deleted or disabled, and the
  honest limit: the Operator can act on assets it controls but cannot
  recall copies already distributed to third parties or "untrain" models
  already released.
- **Retention and access** — where the recordings and consent evidence
  live, who can access them, and for how long.
- **Data protection classification** — whether the voice recordings are
  biometric or special-category data under the governing law, and what
  that requires (legal basis, notices, transfers).
- **Governing law and venue.**

## English template

```text
MULTIVOICE SPEAKER RELEASE AND CONSENT FORM
Template - requires review by a qualified lawyer before use.
Version: ____ (form revision)   Date: ____

1. PARTIES
   Speaker (full legal name): ____________________________________
   Date of birth: ____   Nationality / residence: ________________
   Contact (email, phone, address): ______________________________
   Identity document (type and number, if required): _____________
   Operator (legal name and address): ____________________________
   ("the Operator", acting for the MultiVoice project)
   Private consent ID (used instead of the Speaker's name in all
   recording files): ____________
   Custodian of this signed form (name, restricted-access location):
   ________________________________________________________________
   This form is stored separately from the Recordings. Recording
   files, sidecars, and session records carry only the consent ID.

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

3. THE SPEAKER'S CHOICES
   Each choice is separate and optional, except choice A, without
   which no recording takes place. The Operator may do only what the
   Speaker has ticked "yes". Where two provisions of this form seem to
   conflict, the narrower permission applies.

   A. Training. The Operator may use the Recordings to train,
      fine-tune, adapt, and evaluate text-to-speech and related
      speech models, including models that can synthesize speech in
      the Speaker's voice.                         [ ] yes   [ ] no
      If "no": no recording takes place and this form ends.
   B. Publication of raw recordings. The Operator may publish and
      distribute the Recordings as an open dataset under the license
      named in clause 4.                           [ ] yes   [ ] no
      If "no": the Recordings stay private, are used only as in
      choice A, and are not published or shared.
   C. Downloadable model weights. The Operator may publish and
      distribute weights of models trained on the Recordings, under
      the license named in clause 4.               [ ] yes   [ ] no
      If "no": models trained on the Recordings are not released for
      download; they may be used only by the Operator and, if choice E
      is "yes", through MultiVoice Cloud.
   D. Commercial use. The Operator and recipients of released
      material may use it commercially, within the license terms.
                                                   [ ] yes   [ ] no
      If "no": use is limited to non-commercial purposes, and the
      Operator will not include the voice in any release or service
      that allows commercial use.
   E. MultiVoice Cloud preset. The Operator may offer the voice as a
      preset in MultiVoice Cloud, the Operator's hosted
      synthesis service.                           [ ] yes   [ ] no
      If "no": the voice is not offered in MultiVoice Cloud.
   F. Attribution. The Speaker's name may be published with the
      voice or its models, as credited in clause 6.
                                                   [ ] yes   [ ] no
      If "no": the voice is credited anonymously.
   If B, C, and E are all "no", the voice is private. The Speaker may
   then ask that it be available to the Speaker alone:
                                                   [ ] yes   [ ] no
   The Speaker's refusal of any choice other than A does not affect
   the Speaker's compensation in clause 6 unless clause 6 says so.
   The Operator will not synthesize speech in the Speaker's voice for
   any other purpose without a new, documented consent.

4. LICENSES AND LICENSE VERSION
   Recordings, if published under choice B, are released under:
   ________________________________________________________________
   Model weights, if published under choice C, are released under the
   MultiVoice Model License, version / commit: ___________________
   (the Operator states the version reviewed by counsel; the
   repository text may be marked "draft pending legal review", and
   the Speaker receives the exact text before signing).
   The license carries use-based restrictions, for example: no
   impersonation without consent, no fraud, no disinformation
   presented as real speech.

5. VOICE USE AND SAFEGUARDS
   The Operator will not use the Speaker's voice to impersonate the
   Speaker or any other person without separate documented consent,
   for fraud, or for disinformation presented as real speech.
   Synthesized output is watermarked for attribution. The Speaker
   understands that a watermark is an attribution aid, not
   protection: a determined attacker can remove it, and audio that
   has been published or downloaded cannot be recalled.

6. NAME, CREDIT, AND COMPENSATION
   Credit line, if choice F is "yes": ____________________________
   Compensation: ___________________________________________________
   (amount, currency, payment schedule, or "unpaid participation")
   Expenses reimbursed: ____________________________________________

7. WITHDRAWAL
   The Speaker may withdraw consent at any time by writing to:
   __________________ (contact). The Operator will confirm receipt
   in writing.
   (a) Assets the Operator controls. Within ____ days of withdrawal
       the Operator will: stop new recording and new training on the
       Recordings; delete the Recordings and derived training data
       from its own stores, except copies it must keep by law;
       disable the voice in its hosted services, including
       MultiVoice Cloud; stop distributing the Recordings and model
       weights through channels it controls and ask the platforms
       that host them to remove them; and, for models it has trained
       but not distributed, retrain without the Speaker's data or
       retire them, where reasonably practicable: __________________.
   (b) Copies already distributed. The Operator cannot recall or
       delete copies that third parties have already received:
       downloaded dataset files and model weights, audio already
       published or synthesized by others, and models trained or
       fine-tuned by others on released material. Licenses already
       granted to those recipients continue as the law permits. The
       Operator will say so plainly before signature, will note the
       withdrawal in the dataset and model documentation, and will
       not make further releases that include the Speaker's data.
   (c) Consent evidence is kept only as clause 8 states.

8. PERSONAL DATA AND RETENTION
   Voice recordings can be biometric or otherwise sensitive personal
   data, depending on how they are processed and on the applicable
   law. The Operator treats them as sensitive in every case.
   Classification and legal basis under the governing law:
   ________________________________________________________________
   Storage location and access for the Recordings: _________________
   Storage location and access for this form (restricted, separate
   from the Recordings): __________________________________________
   Retention period for Recordings and consent evidence: ___________
   The Speaker may request access, correction, and deletion of their
   personal data, subject to clause 7 and applicable law. Consent
   evidence (this form, and any consent audio with its hash and
   timestamp) is kept for the period above, encrypted and
   access-logged.

9. TERM, WARRANTIES, AND LAW
   Term of the grant: ______________________________________________
   The Speaker confirms that they are the person named above, are an
   adult (at least 18 years old, or of full age under the governing
   law if higher) and have full legal capacity to sign for
   themselves, are not bound by a conflicting exclusive agreement,
   and that the Recordings will not infringe third-party rights. No
   other person may sign for the Speaker.
   Governing law: ____________   Venue: ____________________________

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
Шаблон - требует проверки квалифицированным юристом до использования.
Версия формы: ____   Дата: ____

1. СТОРОНЫ
   Диктор (полное имя): ____________________________________________
   Дата рождения: ____   Гражданство / место жительства: ___________
   Контакты (email, телефон, адрес): _______________________________
   Документ, удостоверяющий личность (вид и номер, если требуется):
   ________________________________________________________________
   Оператор (юридическое наименование и адрес): ____________________
   («Оператор», действующий в интересах проекта MultiVoice)
   Закрытый идентификатор согласия (используется вместо имени Диктора
   во всех файлах записи): ____________
   Хранитель подписанной формы (имя, место с ограниченным доступом):
   ________________________________________________________________
   Эта форма хранится отдельно от Записей. Файлы записи, сопроводительные
   файлы и записи сессий содержат только идентификатор согласия.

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

3. ВЫБОР ДИКТОРА
   Каждый выбор отдельный и добровольный, кроме выбора A: без него
   запись не проводится. Оператор вправе делать только то, что Диктор
   отметил «да». Если два положения формы кажутся противоречивыми,
   применяется более узкое разрешение.

   A. Обучение. Оператор может использовать Записи для обучения,
      дообучения, адаптации и оценки моделей синтеза речи и связанных
      речевых моделей, включая модели, способные синтезировать речь
      голосом Диктора.                              [ ] да   [ ] нет
      При «нет»: запись не проводится, форма утрачивает силу.
   B. Публикация исходных записей. Оператор может публиковать и
      распространять Записи как открытый набор данных на лицензии из
      пункта 4.                                     [ ] да   [ ] нет
      При «нет»: Записи остаются закрытыми, используются только как в
      выборе A, не публикуются и никому не передаются.
   C. Скачиваемые веса моделей. Оператор может публиковать и
      распространять веса моделей, обученных на Записях, на лицензии
      из пункта 4.                                  [ ] да   [ ] нет
      При «нет»: модели, обученные на Записях, не выпускаются для
      скачивания; ими может пользоваться только Оператор и, если
      выбор E — «да», через MultiVoice Cloud.
   D. Коммерческое использование. Оператор и получатели
      опубликованных материалов могут использовать их в коммерческих
      целях в рамках условий лицензии.              [ ] да   [ ] нет
      При «нет»: использование ограничено некоммерческими целями, и
      Оператор не включит голос ни в один выпуск или сервис,
      допускающий коммерческое использование.
   E. Пресет в MultiVoice Cloud. Оператор может предлагать голос как
      пресет в MultiVoice Cloud, размещённом сервисе синтеза речи
      Оператора.                                    [ ] да   [ ] нет
      При «нет»: голос не предлагается в MultiVoice Cloud.
   F. Указание авторства. Имя Диктора может публиковаться вместе с
      голосом или его моделями, как указано в пункте 6.
                                                    [ ] да   [ ] нет
      При «нет»: голос указывается без имени.
   Если B, C и E — «нет», голос закрытый. Тогда Диктор может
   попросить, чтобы он был доступен только самому Диктору:
                                                    [ ] да   [ ] нет
   Отказ от любого выбора, кроме A, не влияет на вознаграждение по
   пункту 6, если пункт 6 не говорит иного. Оператор не будет
   синтезировать речь голосом Диктора для иных целей без нового
   документированного согласия.

4. ЛИЦЕНЗИИ И ВЕРСИЯ ЛИЦЕНЗИИ
   Записи, если публикуются по выбору B, распространяются под
   лицензией: ____________________________________________________
   Веса моделей, если публикуются по выбору C, распространяются под
   MultiVoice Model License, версия / коммит: _____________________
   (Оператор указывает версию, проверенную юристом; текст в
   репозитории может быть помечен как «черновик, ожидает юридической
   проверки», и Диктор получает точный текст до подписания).
   Лицензия содержит ограничения по использованию, например: запрет
   выдавать себя за другого без согласия, запрет мошенничества и
   дезинформации, выдаваемой за живую речь.

5. ИСПОЛЬЗОВАНИЕ ГОЛОСА И ЗАЩИТНЫЕ МЕРЫ
   Оператор не будет использовать голос Диктора для выдачи себя за
   Диктора или иное лицо без отдельного документированного согласия,
   для мошенничества или для дезинформации, выдаваемой за живую речь.
   Синтезированный вывод помечается водяным знаком для атрибуции.
   Диктор понимает, что водяной знак — средство атрибуции, а не
   защиты: мотивированный злоумышленник может его удалить, а
   опубликованное или скачанное аудио нельзя отозвать.

6. ИМЯ, УКАЗАНИЕ АВТОРСТВА И ВОЗНАГРАЖДЕНИЕ
   Строка указания авторства, если выбор F — «да»: ________________
   Вознаграждение: _________________________________________________
   (сумма, валюта, график выплат либо «безвозмездное участие»)
   Возмещаемые расходы: ____________________________________________

7. ОТЗЫВ СОГЛАСИЯ
   Диктор может отозвать согласие в любое время, написав по адресу:
   __________________ (контакт). Оператор письменно подтвердит
   получение.
   (a) Активы под контролем Оператора. В течение ____ дней после
       отзыва Оператор: прекращает новые записи и новое обучение на
       Записях; удаляет Записи и производные обучающие данные из
       своих хранилищ, кроме копий, которые обязан хранить по закону;
       отключает голос в своих размещённых сервисах, включая
       MultiVoice Cloud; прекращает распространение Записей и весов
       моделей по каналам, которые контролирует, и просит площадки,
       где они размещены, их удалить; а для обученных, но не
       распространённых моделей — переобучает их без данных Диктора
       или выводит из использования, если это разумно осуществимо:
       ____________________.
   (b) Уже распространённые копии. Оператор не может отозвать или
       удалить копии, которые уже получили третьи лица: скачанные
       файлы набора данных и веса моделей, уже опубликованное или
       синтезированное другими аудио, а также модели, обученные или
       дообученные другими на опубликованных материалах. Выданные
       этим получателям лицензии продолжают действовать в пределах,
       допускаемых законом. Оператор прямо разъясняет это до
       подписания, отмечает отзыв в документации набора данных и
       моделей и не будет делать новых выпусков, включающих данные
       Диктора.
   (c) Доказательства согласия хранятся только как указано в пункте 8.

8. ПЕРСОНАЛЬНЫЕ ДАННЫЕ И ХРАНЕНИЕ
   Записи голоса могут быть биометрическими или иными
   чувствительными персональными данными — в зависимости от способа
   обработки и применимого права. Оператор в любом случае обращается
   с ними как с чувствительными.
   Классификация и правовое основание по применимому праву:
   ________________________________________________________________
   Место хранения Записей и доступ: ________________________________
   Место хранения этой формы (с ограниченным доступом, отдельно от
   Записей) и доступ: _____________________________________________
   Срок хранения Записей и доказательств согласия: _________________
   Диктор вправе запрашивать доступ, исправление и удаление своих
   персональных данных с учётом пункта 7 и применимого права.
   Доказательства согласия (эта форма и любое аудио согласия с его
   хешем и отметкой времени) хранятся указанный срок, в зашифрованном
   виде и с журналированием доступа.

9. СРОК, ЗАВЕРЕНИЯ И ПРИМЕНИМОЕ ПРАВО
   Срок предоставления прав: _______________________________________
   Диктор подтверждает, что является указанным лицом, совершеннолетним
   (не моложе 18 лет или достигшим полного совершеннолетия по
   применимому праву, если оно устанавливает более высокий возраст) и
   полностью дееспособным для подписания от своего имени, не связан
   конфликтующим исключительным договором и что Записи не нарушают
   прав третьих лиц. За Диктора не вправе подписывать никакое другое
   лицо.
   Применимое право: ____________   Подсудность: ___________________

10. ПОДПИСИ
    Подписывается до начала любой записи.
    Диктор: ______________________   Дата: ____   Место: ___________
    Представитель Оператора: _____   Дата: ____   Должность: _______
    Переводчик / свидетель, если есть: _  Дата: ____   Язык: ________
    Диктор получил копию этой формы: [ ] да
```

## Tajik version

**Placeholder — translation pending native review.** A Tajik version is
required before recording speakers who read Tajik only. It must be
prepared by a native Tajik speaker and reviewed by the same qualified
lawyer, then added here as `speaker-release-template.tg.md` and linked
from this page. It must carry the same separate choices, the adults-only
confirmation with no guardian provision, and the same withdrawal limits as
the English text. Do not machine-translate the form: policy text needs
native review ([documentation guide](../contributing/documentation-guide.md)).
Until it exists, use a qualified interpreter, record the interpreter's name
and language on the signed form, and give the speaker a copy in a language
they read.

## Related pages

- [Record a pilot voice](../how-to/record-a-pilot-voice.md) — the
  recording procedure that requires this form.
- [Voice cloning and consent](../explanation/voice-cloning-and-consent.md)
  — the separate, stricter consent lifecycle for cloning a voice.
- [Data strategy](../explanation/data-strategy.md) — consent rules for
  every data source.
- [Datasheet template](../data/datasheet-template.md) — where the signed
  consent is recorded for each dataset.
