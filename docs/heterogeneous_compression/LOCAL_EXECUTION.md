# Локальный исполнитель для ResNet18 и E0/E1/E2

База реализации — `9d06eef`, ветка `integration/heterogeneous-compression`, PR #167 в `svd_compression`. План от 02.12.2026 включает существующий архив Fashion-MNIST, локальный профиль #99 и CV-серию на Ryzen 9 5950X и RTX 4080.

| Граница | Контракт и проверка |
|---|---|
| Локальный запуск | Отдельный профиль Windows с внешним сроком и контролем только собственного дерева процессов. При потере наблюдения результат частичный. |
| Данные и веса | Восстановление из проверенного checkpoint, совпадение исходных ролей fit/calibration/Vsearch/Vreport, оценка Vreport после фиксации финалистов. |
| CV | Общие рецепты G1, 200 SGD на кандидат, независимая загрузка ORT, фактические байты пакета, нулевой бюджет обучения M0 с нуля. |
| Поиск | Существующие `run_search`, SPEA2 и политики E0/E1/E2. Два семени, восемь общих начальных решений и 24 попытки на режим. Поздние результаты учитываются в расходе и исключаются из выбора. |
| Задержка | Сырые пары, одинаковые графы для A/A, допуск по показателю и пакету. RTX измеряет вещественные графы, CPU — пакеты ORT. |

Потребители `heterogeneous_series.run_series` сохраняют свой аппаратный контракт. Для локального профиля используется отдельный исполнитель, который вызывает существующие `compile_genotype`, `recover_owned`, `export_onnx_qdq` и `run_search`. Проверки бюджета и выбора работают на синтетических данных. Экспериментальные запуски имеют раздельные каталоги и квитанции.

## Порядок запуска

Сначала используйте среду #99 с Python 3.10.0 и PyTorch 2.2.0+cpu. Указывайте новые каталоги для каждой команды. `fashion_multim0_audit` проверяет уже записанные результаты без инференса. Допуск `compression_search_cpu_observation` проверяет учёт памяти и завершение собственного дерева процессов через Windows Job Object. Его квитанция нужна пакету `compression_search_local_ms`, который читает закреплённые веса DigitsMLP и матричные источники прежнего пакета. Для восстановления среды сравниваются пары «пакет, версия». В M+S передайте полный SHA согласованной чистой рабочей копии с исполнителем через `$msRevision`. База `9d06eef` служит исторической ссылкой. Хеши исполняемых файлов сверяются перед каждой задачей.

Для `$inventory` используйте извлечённый без изменения байтов `artifact-manifest.json` из №140, коммит `8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52`. Получите его через `git archive` по пути `docs/svd_compression/results/issue-99-local-2-2026-10-21/artifact-manifest.json` и распакуйте вне checkout. Исполнитель проверяет исходный SHA-256, а затем сверяет по этому манифесту исторические веса, данные и исходный `protocol.json` рядом с каталогом `sources`.

```powershell
& $cpuPython -m fedcore.experiments.fashion_multim0_audit --source $fashionArchive --output "$runs/01-fashion/audit.json"
& $cpuPython -m fedcore.experiments.compression_search_cpu_observation "$runs/02-observation"
& $cpuPython -m fedcore.experiments.compression_search_local_ms --output "$runs/03-issue99-ms" `
  --source-root $digitsSources --matrix-source-root $matrixSources `
  --observation "$runs/02-observation/observation-receipt.json" `
  --approved-plan $localPlan --independent-auditor $historicalAudit `
  --source-revision $msRevision --published-inventory $inventory
```

Для CV используйте Python с PyTorch 2.2.0+cu121, torchvision 0.17.0+cu121, ONNX 1.16.2, ONNX Runtime 1.18.1, `psutil` и `pywin32`. `$checkpoint` указывает на сохранённые веса M0, `$cifarRoot` — на родительский каталог `cifar-10-batches-py`, `$gpuUuid` — на UUID RTX 4080. Windows GPU Engine и `nvidia-smi` проверяют нагрузку и свободную память. CUDA Driver API подтверждает UUID фактического CUDA-контекста. Исполнитель сохраняет сведения о среде, источниках и наблюдении. Временные файлы ONNX размещаются под коротким ASCII-путём `D:/FedCore-local-tmp`.

```powershell
$inputs = @('--checkpoint', $checkpoint, '--data-root', $cifarRoot)
& $cudaPython scripts/run_heterogeneous_local.py --stage noise --output "$runs/04-rtx-noise" --uuid $gpuUuid @inputs
& $cudaPython scripts/run_heterogeneous_local.py --stage pilot --output "$runs/05-cv-pilot" --uuid $gpuUuid @inputs
$pilot = "$runs/05-cv-pilot/work/pilot.json"
& $cudaPython scripts/run_heterogeneous_local.py --stage search --output "$runs/06-evo" --uuid $gpuUuid --pilot $pilot @inputs
& $cudaPython scripts/run_heterogeneous_local.py --stage cpu_timing --output "$runs/07-cpu-timing" `
  --pilot $pilot --search "$runs/06-evo/work/panel.json" @inputs
& $cudaPython scripts/run_heterogeneous_local.py --stage gpu_timing --output "$runs/07-rtx-timing" --uuid $gpuUuid `
  --pilot $pilot --noise "$runs/04-rtx-noise/summary.json" @inputs
```

Переход к поиску требует завершённого пилота и длительности полного цикла до 100 с. Последующее измерение на RTX открывается отдельно для каждого сочетания размера пакета и показателя, прошедшего оба окна A/A. Для задержки на CPU нужен финалист E2 для семени 101. `resources.jsonl`, `active-request.json`, журналы этапов и квитанции надзора сохраняют состояние при остановке. Папки с частичными результатами остаются доступными для проверки.

После наблюдавшегося сбоя `float-inferred.onnx` в Q-only аргумент `--resume-pilot-from` принимает каталог незавершённого пилота. Укажите новый `--output`. Исполнитель сверяет закрытие прежнего дерева, исходный срок, готовые пакеты и оплаченные 200 SGD Q-only. Остаются семь ещё не начатых циклов. Итоговый набор помечается частичным и закрывает допуск к поиску.
