# A100: завершение из полной M0, 26.10.2026

`raw/` содержит неизменённые свидетельства одного завершённого продолжения. Двадцать бинарных файлов остаются на A100; их SHA-256, размеры, время записи и тензорные ZIP-хранилища записаны в completion-file-inventory.json. Архив передачи не дублируется в Git; его контрольная сумма находится в export-receipt.json.

`inputs/` — отдельная побайтная копия опубликованного неуспешного parent report и его окружения; это исходные входы, а не результат нового запуска. `validation/` хранит подготовительные CPU-проверки и проверку сохранности. Первый installed-preflight.json зафиксировал нехватку вынесенных журналов в старом пути до CUDA; complete-parent-preflight.json подтверждает успех после создания отдельного полного parent-snapshot. Официальный test в подготовке не оценивался.

Для пересчёта нужны Python 3.10, NumPy и полные каталоги `raw/` и `inputs/` из [архива №140](https://github.com/v1docq/FedCore/tree/8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52/docs/svd_compression/results/a100-completion-2026-10-26). Шаблон `tools/completion-report.template.html` поставляется рядом с генератором и совпадает с файлом из архива. Пересчёт не запускает модели и не требует PyTorch или CUDA.

Выполните команды из корня репозитория. Распакуйте архив в новый каталог, чтобы сохранить исходные байты файлов, включая переводы строк. Если указанная ревизия уже доступна локально, пропустите `git fetch`.

```powershell
git fetch origin refs/pull/140/head
$pilot = 'docs/svd_compression/results/a100-completion-2026-10-26'
$work = New-Item -ItemType Directory -Path C:/path/to/new-completion
git archive --format=tar --output="$work/evidence.tar" 8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52 -- "$pilot/raw" "$pilot/inputs"
tar -xf "$work/evidence.tar" -C "$work"
python "$pilot/tools/analyze_completion.py" "$work/$pilot/raw" "$work/analysis" --parent-report "$work/$pilot/inputs/report.json"
python "$pilot/tools/build_completion_report.py" "$work/analysis" "$work/report"
```

MD/HTML располагаются в docs/svd_compression рядом с results, чтобы относительные ссылки работали. Расход — 3339,3260714150965 прежних секунд плюс полный внешний слот продолжения 151,8612541258335 секунды. Автоматических повторов нет. 5000 строк предсказаний перенесены из parent M0; 90 000 вычислены в продолжении. Выполнены ровно пять восстановлений по 200 обновлений, оценки шести артефактов на отложенном тесте и заранее ограниченные A/A; сравнений компактных моделей A/B нет из-за непрохождения A/A.

Манифест фиксирует байты всех опубликованных материалов; собственный хеш манифеста в него не включён. До открытия test зафиксированы шесть артефактов. Старые рабочие копии и каталоги результатов не переписывались.
