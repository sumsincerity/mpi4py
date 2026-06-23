## Установка

```bash
# MPI
brew install open-mpi #ТАК КАК У МЕНЯ MACOS

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Запуск

Последовательная версия:

```bash
.venv/bin/python src/sequential.py --users 1 2 4 5 --topn 10
python src/sequential.py --users 1 2 4 5 --topn 10
```

Распределённая версия (4 процесса):

```bash
mpiexec -n 4 .venv/bin/python src/mpi_cf.py --users 1 2 4 5 --topn 10
mpiexec -n 4 python src/mpi_cf.py --users 1 2 4 5 --topn 10
```

Бенчмарк ускорения:

```bash
.venv/bin/python src/benchmark.py --procs 1 2 4 8 --users 1 2 4 5
python src/benchmark.py --procs 1 2 4 8 --users 1 2 4 5
```

## Параметры

- `--users` — список `userId` для рекомендаций
- `--topn` — число рекомендаций (по умолчанию 10)
- `--topk` — число соседей в KNN (по умолчанию 50)
- `--minsup` — мин. число соседей для надёжной рекомендации (по умолчанию 3)
- `--procs` — (benchmark) число процессов, например `1 2 4 8`

## Файлы

- `src/data.py` — загрузка CSV, матрица оценок
- `src/recommend.py` — ядро CF (похожесть, предсказание, top-N)
- `src/sequential.py` — последовательная версия
- `src/mpi_cf.py` — распределённая версия (mpi4py)
- `src/benchmark.py` — замер ускорения

## Примеры вывода

Последовательная версия:

```text
$ python src/sequential.py --users 1 2 4 5 --topn 10

Пользователь 1: top-10 рекомендаций
  Wallace & Gromit: The Best of Aardman Animation (1996)        оценка=5.000
  Cocaine Cowboys (2006)                                        оценка=5.000
  Priceless (Hors de prix) (2006)                               оценка=5.000
  Snow White and the Seven Dwarfs (1937)                        оценка=5.000
  Lilo & Stitch (2002)                                          оценка=5.000
  Lives of Others, The (Das leben der Anderen) (2006)           оценка=5.000
  Reefer Madness: The Movie Musical (2005)                      оценка=5.000
  Jackass: The Movie (2002)                                     оценка=5.000
  On the Waterfront (1954)                                      оценка=5.000
  Good, the Bad and the Ugly, The (Buono, il brutto, il cattivo, Il) (1966)  оценка=5.000

Пользователь 2: top-10 рекомендаций
  Wonder (2017)                                                 оценка=4.554
  Incendies (2010)                                              оценка=4.422
  Scarface (1983)                                               оценка=4.366
  Reservoir Dogs (1992)                                         оценка=4.308
  Apocalypse Now (1979)                                         оценка=4.273
  Fight Club (1999)                                             оценка=4.145
  Saving Private Ryan (1998)                                    оценка=4.125
  Captain America: The Winter Soldier (2014)                    оценка=4.122
  Louis C.K.: Live at the Beacon Theater (2011)                 оценка=4.107
  John Wick (2014)                                              оценка=3.989

Пользователь 4: top-10 рекомендаций
  Secrets & Lies (1996)                                         оценка=5.000
  To Kill a Mockingbird (1962)                                  оценка=5.000
  All About Eve (1950)                                          оценка=5.000
  Alphaville (Alphaville, une étrange aventure de Lemmy Caution) (1965)  оценка=5.000
  Chinese Ghost Story, A (Sinnui yauwan) (1987)                 оценка=5.000
  Army of Darkness (1993)                                       оценка=4.950
  Bicycle Thieves (a.k.a. The Bicycle Thief) (a.k.a. The Bicycle Thieves) (Ladri di biciclette) (1948)  оценка=4.935
  Great Escape, The (1963)                                      оценка=4.877
  American: The Bill Hicks Story (2009)                         оценка=4.864
  Long Goodbye, The (1973)                                      оценка=4.851

Пользователь 5: top-10 рекомендаций
  Fantasia (1940)                                               оценка=4.944
  Little Mermaid, The (1989)                                    оценка=4.814
  In America (2002)                                             оценка=4.568
  Seven (a.k.a. Se7en) (1995)                                   оценка=4.526
  20,000 Leagues Under the Sea (1916)                           оценка=4.199
  Saving Private Ryan (1998)                                    оценка=4.003
  Philadelphia (1993)                                           оценка=3.983
  Forrest Gump (1994)                                           оценка=3.941
  Alaska (1996)                                                 оценка=3.656
  Jurassic Park (1993)                                          оценка=3.654

[seq] время вычислений: 0.7567 c
```

Распределённая версия (MPI):

```text
$ mpiexec -n 4 python src/mpi_cf.py --users 1 2 4 5 --topn 10

Пользователь 1: top-10 рекомендаций
  Wallace & Gromit: The Best of Aardman Animation (1996)        оценка=5.000
  Cocaine Cowboys (2006)                                        оценка=5.000
  Priceless (Hors de prix) (2006)                               оценка=5.000
  Snow White and the Seven Dwarfs (1937)                        оценка=5.000
  Lilo & Stitch (2002)                                          оценка=5.000
  Lives of Others, The (Das leben der Anderen) (2006)           оценка=5.000
  Reefer Madness: The Movie Musical (2005)                      оценка=5.000
  Jackass: The Movie (2002)                                     оценка=5.000
  On the Waterfront (1954)                                      оценка=5.000
  Good, the Bad and the Ugly, The (Buono, il brutto, il cattivo, Il) (1966)  оценка=5.000

Пользователь 2: top-10 рекомендаций
  Wonder (2017)                                                 оценка=4.554
  Incendies (2010)                                              оценка=4.422
  Scarface (1983)                                               оценка=4.366
  Reservoir Dogs (1992)                                         оценка=4.308
  Apocalypse Now (1979)                                         оценка=4.273
  Fight Club (1999)                                             оценка=4.145
  Saving Private Ryan (1998)                                    оценка=4.125
  Captain America: The Winter Soldier (2014)                    оценка=4.122
  Louis C.K.: Live at the Beacon Theater (2011)                 оценка=4.107
  John Wick (2014)                                              оценка=3.989

Пользователь 4: top-10 рекомендаций
  Secrets & Lies (1996)                                         оценка=5.000
  To Kill a Mockingbird (1962)                                  оценка=5.000
  All About Eve (1950)                                          оценка=5.000
  Alphaville (Alphaville, une étrange aventure de Lemmy Caution) (1965)  оценка=5.000
  Chinese Ghost Story, A (Sinnui yauwan) (1987)                 оценка=5.000
  Army of Darkness (1993)                                       оценка=4.950
  Bicycle Thieves (a.k.a. The Bicycle Thief) (a.k.a. The Bicycle Thieves) (Ladri di biciclette) (1948)  оценка=4.935
  Great Escape, The (1963)                                      оценка=4.877
  American: The Bill Hicks Story (2009)                         оценка=4.864
  Long Goodbye, The (1973)                                      оценка=4.851

Пользователь 5: top-10 рекомендаций
  Fantasia (1940)                                               оценка=4.944
  Little Mermaid, The (1989)                                    оценка=4.814
  In America (2002)                                             оценка=4.568
  Seven (a.k.a. Se7en) (1995)                                   оценка=4.526
  20,000 Leagues Under the Sea (1916)                           оценка=4.199
  Saving Private Ryan (1998)                                    оценка=4.003
  Philadelphia (1993)                                           оценка=3.983
  Forrest Gump (1994)                                           оценка=3.941
  Alaska (1996)                                                 оценка=3.656
  Jurassic Park (1993)                                          оценка=3.654

MPI_TIME size=4 time=0.456361
```

Бенчмарк ускорения:

```text
$ python src/benchmark.py --procs 1 2 4 8 --users 1 2 4 5
Эталон: последовательная реализация
T_seq = 0.9254 c

  процессы     время, c    ускорение    эффект.
------------------------------------------------
         1       1.1572         0.80       0.80
         2       0.4260         2.17       1.09
         4       0.2620         3.53       0.88
         8       0.2340         3.95       0.49
```
