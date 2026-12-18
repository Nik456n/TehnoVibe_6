# Как работаем в команде

Задания по людям — в [TASKS.md](TASKS.md). Описание проекта — в [README](../README.md).

## С чего начать (каждому)

Нужны Git, Python 3.10 или новее и PyCharm.

1. Принять приглашение: письмо от GitHub или страница https://github.com/Nik456n/TehnoVibe_6/invitations
2. В PyCharm: **Git → Clone** (если меню Git нет — **VCS → Get from Version Control**), адрес `https://github.com/Nik456n/TehnoVibe_6.git`, войти в GitHub, когда спросит.
3. Открыть вкладку **Terminal** внизу PyCharm и выполнить по очереди.

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python schema.py data/synthetic/mock_policy.json
python -m pytest -q
```

macOS и Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python schema.py data/synthetic/mock_policy.json
python -m pytest -q
```

Должно получиться:

- `OK: Учебный страховщик (вымышленный), правил 7, франшиз 2`
- тесты проходят; несколько пропущенных (`skipped`) — это нормально: им нужны PDF правил из `data/raw/`, которые не лежат в репозитории.

Если Windows не даёт включить окружение («выполнение сценариев отключено»), выполнить `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` и повторить `.venv\Scripts\activate`.

## Как работаем вместе

Каждый делает свою задачу в отдельной ветке, тимлид вливает её в `main`.

Один раз представиться Git:

```
git config --global user.name "Имя Фамилия"
git config --global user.email "почта от GitHub"
```

Начать задачу (название ветки своё, например `task1-parser`):

```
git switch main
git pull
git switch -c task1-parser
```

Отправить сделанное:

```
git status
git add <свои файлы>
git commit -m "Что сделано"
git push -u origin task1-parser
```

Затем на странице репозитория нажать **Compare & pull request** и написать тимлиду.

## Кто что меняет

| Что | Кто меняет |
|---|---|
| `schema.py`, `extract.py`, `prompt.txt`, `prompt_terms.txt` | только вместе, через тимлида |
| `metrics.py`, `demo_data/`, `data/synthetic/` | тимлид |
| `web/` | №4, дизайнер |
| `data/gold/`, `data/sources.csv`, `docs/analogous_solutions.md` | №5 и тимлид |
| `data/model_eval/`, `reports/` | №2 |
| `requirements.txt` | все, по согласованию |

## Чего нельзя класть в репозиторий

- Ключ GigaChat, файлы `.env`, сертификаты.
- Настоящие полисы и любые персональные данные.
- Скачанные PDF страховщиков.

Перед каждым `git commit` смотреть `git status`. Если ключ всё же попал в репозиторий, сразу перевыпустить его и сказать тимлиду: удаления файла недостаточно, он остаётся в истории.

Настоящие полисы для проверки храним у себя в папке `data/private/` (создать самому, в Git она не попадает).

## Договорённости

- **Номера пунктов** №1, №2 и №5 пишут одинаково. Если в документе нумерация вида `5.2.3`, так и пишем. Если статьями (как у Ингосстраха): `ст.21 п.1`, а для отдельной статьи 21.1 — `ст.21.1 п.1`.
- **Проверочные документы** при настройке не открываем и не показываем нейросети. Берём не те страховщики, что для настройки.
- **Разметку** делаем сами и не глядя на ответы программы; всё, что в ней взято из черновика нейросети, сверяем с оригинальным PDF и отмечаем в `data/gold/README.md`.
- Если разметку приходится править после того, как увидели результаты замера, об этом пишем открыто (в описании изменения и в итоговых цифрах).
