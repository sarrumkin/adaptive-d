# Адаптивное сокращение словаря для спекулятивного декодирования

[Отчёт](main.pdf) · [Текст](main.tex) · [Библиография](lit.bib)

## Build

Для готовых таблиц и схем нужны только XeLaTeX, BibTeX и TeX Live с русским модулем Babel, шрифтами CM Unicode, natbib и PGFPlots. Из каталога этой статьи выполните

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

В Overleaf выберите `main.tex` и XeLaTeX. Векторные схемы уже собраны. Файлы `model.tex`, `experiment.tex` и `results.tex` содержат текст, `plot.tex` строит график. Изменяемые числовые значения вынесены в `measurements.tex`.

## Verify

В полном архиве исследования отчёт располагается в `article/`. Относительные ссылки PDF ведут к коду и данным после распаковки архива с сохранением структуры каталогов. В отдельном архиве LaTeX есть всё для вёрстки. Повторный расчёт требует данных из репозитория.

Из корня репозитория в Python 3.12 выполните

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-audit.txt
.venv/bin/python reproduce.py check
```

Проверка пересчитывает скорость, парные интервалы и совпадения с AR. Она сверяет таблицы и значения на графике с `measurements.tex`. Чтобы обновить числа после пересчёта данных, выполните `python3 article/measure.py`. Первая и вторая выборки хранятся в `analysis/summary.json` и `analysis/replication/summary.json`. Условия калибровки приведены в `analysis/calibration.tsv`.

## Figures

Схемы редактируются в [projection.mmd](projection.mmd) и [choice.mmd](choice.mmd). Для их повторного экспорта из каталога статьи использована Mermaid CLI 12.2.0.

```sh
for figure in projection choice
do
  npx --yes --package=@mermaid-js/mermaid-cli@12.2.0 mmdc -c mermaid.json -i "$figure.mmd" -o "$figure.pdf"
done
```
