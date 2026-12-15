# Происхождение изменений и результаты

Новые черновики переносят исходные реализации по этапам, сопоставляют их с тестами и ссылаются на исходные обсуждения. GitHub хранит полные ветки и сообщения. Архивные файлы перечислены в [archive.tsv](archive.tsv). Для каждого записаны исходный PR, полный SHA коммита, Git-идентификатор содержимого и путь.

| Источник | Зафиксированная версия | Содержание |
|---|---|---|
| [№140](https://github.com/v1docq/FedCore/pull/140) | [8cfa54d](https://github.com/v1docq/FedCore/tree/8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52) | SVD, G0–G5, Sparse, локальные и A100-пакеты |
| [№166](https://github.com/v1docq/FedCore/pull/166) | [c70d379](https://github.com/v1docq/FedCore/tree/c70d37914b152fd6d8886c4e692e4c8355ed05c2) | Упаковка, квантование, восстановление и поиск |
| [№167](https://github.com/v1docq/FedCore/pull/167) | [f9567f9](https://github.com/v1docq/FedCore/tree/f9567f960fce9ab5698ca3d89db812e4267868ec) | Гетерогенное CV-сжатие и диагностика |
| [№175](https://github.com/v1docq/FedCore/pull/175) | [626df8e](https://github.com/v1docq/FedCore/tree/626df8e22e31f6278ce0aa3a0572253b5eb390ee) | Q-only, фронт Парето и измерение инференса |
| [№176](https://github.com/v1docq/FedCore/pull/176) | [064ccec](https://github.com/v1docq/FedCore/tree/064ccec9b77240a581b0423cedffd81e5d72af6c) | Отбор, H1 и H2 |
| [№177](https://github.com/v1docq/FedCore/pull/177) | [aa661cd](https://github.com/v1docq/FedCore/tree/aa661cd297855ed83bcbaf07a6080c37711d33f3) | Остаточная ветвь Conv2 и общие спектры |

## Ход решений

- Подготовка A100, первое отклонение TensorRT и продолжение с обученной M0. [Подготовка](https://github.com/v1docq/FedCore/pull/140#issuecomment-6601412049) · [Первый допуск](https://github.com/v1docq/FedCore/pull/140#issuecomment-6627411343) · [Повтор](https://github.com/v1docq/FedCore/pull/140#issuecomment-6628628172)
- Отказ Q-only, подготовка и выполнение послойной диагностики. [Q-only](https://github.com/v1docq/FedCore/pull/140#issuecomment-6654781198) · [Подготовка](https://github.com/v1docq/FedCore/pull/140#issuecomment-6655422927) · [Послойный прогон](https://github.com/v1docq/FedCore/pull/140#issuecomment-6659204108)
- CPU-эталон, размещение Q/DQ и переход к локальному профилю. [CPU](https://github.com/v1docq/FedCore/pull/140#issuecomment-6661721788) · [Размещение](https://github.com/v1docq/FedCore/pull/140#issuecomment-6683336045) · [Локальный пакет](https://github.com/v1docq/FedCore/pull/140#issuecomment-7346032884) · [Результаты №167](https://github.com/v1docq/FedCore/pull/167#issuecomment-7346033521)
- H1, наблюдение GPU и сравнение при равном числе оценок. [Запуск](https://github.com/v1docq/FedCore/pull/176#issuecomment-7407104686) · [Переход на NVML](https://github.com/v1docq/FedCore/pull/176#issuecomment-7408783946) · [Vreport](https://github.com/v1docq/FedCore/pull/176#issuecomment-7409177632)
- H2, первый прерванный запуск и завершение сопоставимого поиска. [Остановка](https://github.com/v1docq/FedCore/pull/176#issuecomment-7409994165) · [Равный бюджет и Vreport](https://github.com/v1docq/FedCore/pull/176#issuecomment-7412513803)

Подробные выводы H1 и H2 относятся к одной исходной ResNet18 на CIFAR-10. У H2 восстановленная серия сравнима по числу оценок. Первичная A100-диагностика TensorRT и локальный допуск ORT относятся к разным профилям. Эффекты остаточной ветви и повторного использования спектров на полном цикле требуют собственных сравнений. [Отчёт H1/H2](https://github.com/v1docq/FedCore/blob/064ccec/docs/heterogeneous_compression/LOCAL_PARETO_RESNET18_RESULTS.md) · [№173](https://github.com/v1docq/FedCore/issues/173) · [№174](https://github.com/v1docq/FedCore/issues/174)

## Получение файла из архива

Реестр содержит файлы из №140 и №167. Для №166 и №175–177 таблица источников ведёт к закреплённым коммитам и исходным обсуждениям.

В колонках ревизии и пути выберите нужную запись. В новой рабочей копии загрузите исходный PR и проверьте наличие Git-объекта командой git cat-file -t с идентификатором из третьей колонки. Чтобы восстановить файлы на прежние пути, выполняйте восстановление в выделенной рабочей копии.

```shell
git fetch origin refs/pull/140/head refs/pull/167/head
git ls-tree <commit> -- <path>
git restore --source <commit> --worktree -- <path>
```

Сверьте идентификатор объекта из git ls-tree с третьей колонкой. Исторический тест test_sparse_cv_continuation.py дополнительно использует файл docs/svd_compression/results/a100-pilot-2-2026-10-22/raw/data_roles.json. Абсолютные пути, на которые ссылаются отдельные журналы H1/H2, требуют исходного дерева рабочих артефактов. Полный каталог GitHub PR остаётся источником описаний и комментариев.
