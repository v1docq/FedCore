# Отчёт второго локального пакета issue #99

Отчёт использует записанные события единственного последовательного CPU-запуска. Программы в этой папке не обучают модели и не повторяют измерения. Численные проверки преобразований выполняются самим экспериментальным протоколом; независимый пересчёт проверяет файлы, порядок событий, счётчики, выбор решений и арифметику выводов.

## Архив и границы проверки

[Результаты PR #140](https://github.com/v1docq/FedCore/tree/8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52/docs/svd_compression/results/issue-99-local-2-2026-10-21) закреплены в коммите `8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52`. Если его нет в локальном репозитории, выполните `git fetch origin 8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52`. Для получения исходных байтов без изменения рабочей копии выполните из корня репозитория

```powershell
git archive --format=zip --output=../local2-archive.zip 8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52 docs/svd_compression/results/issue-99-local-2-2026-10-21 docs/svd_compression/issue-99-local-2-report.html docs/svd_compression/issue99-local2-report-source docs/svd_compression/ISSUE_99_LOCAL_2.md
```

После распаковки сверьте SHA-256 командой `Get-FileHash -Algorithm SHA256` для каждого файла. Значения ниже относятся к оригиналам внутри архива.

| Файл | SHA-256 |
| --- | --- |
| `manifest.json` | `8628c089a066a23d37c8d737c513602aeca63cab8cd8512b1b43f7daeeacbc1a` |
| `raw-evidence.zip` | `1178a9608df235c990adee81294f85ae0319f7b3273d09015762b777c797c2d2` |
| `raw-evidence-manifest.json` | `4e9772cde4868fcfcc7c5d6059806a6cf3f9e025ae40efc741d54e398c2e2490` |

`manifest.json` содержит хеши 55 файлов результатов, `published-artifacts.json` охватывает 10 файлов отчёта, а `raw-evidence-manifest.json` описывает 872 файла внутри `raw-evidence.zip`. Если хеши расходятся, остановите проверку и проверьте версию архива. Файлы текущей ветки содержат исправления и отличаются от архивных.

В архивной сводке полным считалось уже назначенное окно поиска. Исправленная проверка учитывает фактическое время работы, причину остановки и полноту каталога. В `jobs/search-*-time-*-E/result.json` все девять поисков E завершились до указанного срока. Эти пары исключаются из сравнения за полные 30 секунд. Проверка файлов не требует обучения.

## Пересчёт данных

Из корня репозитория, с путями к сохранённому запуску и папке результатов:

```powershell
python docs/svd_compression/issue99-local2-report-source/export.py --run RUN --output ARCHIVE
python docs/svd_compression/issue99-local2-report-source/verify_run.py --run RUN --repo FROZEN_F2C9DC5 --report ARCHIVE/independent-audit.json
python docs/svd_compression/issue99-local2-report-source/prepare_report.py --archive ARCHIVE
```

`export.py` создаёт `analysis.json`, архив исходных журналов и перечень артефактов с SHA-256. `verify_run.py` независимо пересчитывает гиперобъём, полные пары, контрольные условия времени, расходы и выбор решений до открытия test. `prepare_report.py` формирует плоские таблицы CSV и снимок `reviewed-snapshot.json` с происхождением данных, определениями показателей и ограничениями.

Бинарные веса остаются в локальной папке запуска. Их размеры и хеши сохранены в `artifact-manifest.json`; отсутствие весов в Git не заменяется искусственными данными. Исторические паспорта DigitsCNN проверяются по объектам Git закреплённого коммита. Полная проверка также требует локальных файлов тензоров и моделей. Сами итоговые таблицы и события доступны в папке результатов и `raw-evidence.zip`.

Для сохранённого `local2-run-1` аргумент `FROZEN_F2C9DC5` указывает на отдельную копию исходников `f2c9dc550544e682ace191631ea36fb3a68ec657`. Проверка также сверяет два явно записанных продолжения и их снимки родительского кода. Исходный допуск остановился после 18 запросов; разрешён ровно один новый допуск. После сбоя чтения статуса на 32×32 выполнялись только ещё не начатые размеры. Исходные часы и сроки сохранены. Матричный пакет частичный; отсутствующие наблюдения не дополняются искусственно.

Команда `node docs/svd_compression/issue99-local2-report-source/write-markdown.mjs` создаёт `ISSUE_99_LOCAL_2.md` из исправленного файла `findings.js`. Архивный HTML сохраняет первоначальный текст. В `validation/` опубликованы независимые программы `audit_extra.py`, `audit_report_data.py`, их результаты и исходные журналы тестов.

## Сборка HTML

Использован общий React/Recharts runtime навыка `data-analytics:build-report`. `ReportContent.jsx`, `findings.js` и `report.css` содержат авторскую часть; встроенные средства просмотра источников, фильтров, редактирования и экспорта сохраняются.

1. Подготовить новый проект командой установленного Data plugin `scripts/prepare-data-app.mjs --surface report --output APP --snapshot ARCHIVE/reviewed-snapshot.json`.
2. Прочитать `APP/AGENTS.md` и указанный подготовительной командой справочник компонентов. Скопировать `ReportContent.jsx`, `findings.js` и `report.css` в `APP/src/content/report/`. Перед сборкой проверить, что в подготовленном проекте есть `APP/src/data-app-public.jsx`.
3. Для повторной сборки того же отчёта сохранить его существующий `id`, пользовательские правки и представление. Скопировать обновлённые проверенные строки в `APP/src/data.json`, сохранив этот `id`.
4. Собрать `scripts/data-app.mjs build --project-dir APP --separate-data` абсолютным Node из среды Codex. Локально обслуживать всю папку `APP/dist` через HTTP на loopback.
5. Проверить графики, точные числа, фильтры, источники и узкую компоновку. После завершения авторской работы установить `buildStatus: "complete"`, пересобрать и обновить тот же адрес просмотра.
6. Выполнить `scripts/data-app.mjs export-offline --project-dir APP --output APP/.data-app-offline/exports/issue-99-local-2-report.html`. Скопировать полученный автономный HTML в `docs/svd_compression/issue-99-local-2-report.html`.

В архив не входят фиктивные дополнительные повторы. Пропуски, неполные серии и непройденные контроли времени остаются видимыми. Разброс трёх поисковых состояний внутри одного разбиения не является доверительным интервалом по независимым моделям.
