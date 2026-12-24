# Все 120 промптов Public при K4

[Состав выборки и результаты](../results.md#состав-тестовых-заданий) · [Снимок входов ORX](orx/test/source.tar.gz)

Порядок внутри блоков совпадает с подачей модели. Приведено содержимое пользовательских сообщений до применения шаблона чата. Нумерация блоков в таблице начинается с 1, поле `block` в ORX начинается с 0. Для показа убраны пробелы в конце строк. Оригиналы находятся в `test.json` внутри снимка ORX, поле `panel` равно `public`.

## Блок 1

### 1.1 · MGSM-ja/32

~~~text
日本語で簡潔に解き方を説明し、最後に答えを数字で書いてください。

ガンターは瓶のジェリービーンズを数えようとしています。友達に、いくつ瓶に入っていると思うか聞きます。ある人は、80と答えます。別の人は、1人目の答えの半分よりも、20多いと答えます。3番目の人は、1人目の回答の25%増だと言います。3人の予想の平均値は何ですか？
~~~

### 1.2 · FLORES-ru-es/908

~~~text
Переведи на испанский.

Горы этого полуострова здесь сливаются с плато, а затем вновь поднимаются и образуют 360-километровую горную систему Элсуэрт, разделённую ледником Миннесота на две части. В северной части, то есть на хребте Сентинел, находятся самые высокие горы Антарктиды — массив Винсон, самая высшая точка которого достигает 4892 м и называется пик Винсон.
~~~

### 1.3 · MGSM-es/32

~~~text
Explica brevemente el cálculo y termina con el resultado.

Gunter está tratando de contar los caramelos de goma que hay en un frasco. Le pregunta a sus amigos cuántos creen que hay en el frasco. Uno dice 80. Otro dice 20 más que la mitad del primero. Un tercero dice un 25 % más que el primero. ¿Cuál es su cálculo promedio?
~~~

### 1.4 · FLORES-es-de/908

~~~text
Traduce el pasaje al alemán.

En este lugar, las montañas de la Península se mezclan con la meseta y luego resurgen para conformar la cordillera de 360 km de las montañas Ellsworth, fraccionada en dos por el glaciar Minnesota. En el sector norte, cordillera Sentinel, se encuentran los picos más elevados de la Antártida, el Macizo de Vinson, con una cumbre a 4892 metros en el Monte Vinson.
~~~

### 1.5 · FLORES-en-ru/908

~~~text
Translate the passage into Russian.

The mountains of the Peninsula here merge into the plateau, then re-emerge to form the 360 km chain of the Ellsworth Mountains, bisected by the Minnesota Glacier. The northern part or Sentinel Range has Antarctica's highest mountains, the Vinson Massif, peaking at 4892 m Mount Vinson.
~~~

### 1.6 · MultiPL-E-js/10

~~~text
Implement the JavaScript function below. Return its complete definition.

//Find the shortest palindrome that begins with a supplied string.
// Algorithm idea is simple:
// - Find the longest postfix of supplied string that is a palindrome.
// - Append to the end of the string reverse of a string prefix that comes before the palindromic suffix.
// >>> make_palindrome("")
// ""
// >>> make_palindrome("cat")
// "catac"
// >>> make_palindrome("cata")
// "catac"
function make_palindrome(string){

~~~

### 1.7 · HumanEval-py/10

~~~text
Implement the Python function below. Return its complete definition.



def is_palindrome(string: str) -> bool:
    """ Test if given string is a palindrome """
    return string == string[::-1]


def make_palindrome(string: str) -> str:
    """ Find the shortest palindrome that begins with a supplied string.
    Algorithm idea is simple:
    - Find the longest postfix of supplied string that is a palindrome.
    - Append to the end of the string reverse of a string prefix that comes before the palindromic suffix.
    >>> make_palindrome('')
    ''
    >>> make_palindrome('cat')
    'catac'
    >>> make_palindrome('cata')
    'catac'
    """

~~~

### 1.8 · XQuAD-ru/57268527708984140094c8c2

~~~text
Ответь на вопрос по тексту короткой фразой.

Джеймса Хаттона зачастую считают первым современным геологом. В 1785 году он представил Эдинбургскому королевскому обществу работу под названием "Теория Земли". В этой работе он объяснял свою теорию о том, что Земля должна быть намного старше, чем предполагалось ранее, чтобы могло пройти достаточно времени для разрушения гор и образования новых камней из осадочных пород на дне моря, которые, в свою очередь, должны были подняться, чтобы стать сушей. Хаттон опубликовал двухтомную версию своих идей в 1795 году (Том 1, Том 2).

Какова главная идея работы Джеймса Хаттона?
~~~

### 1.9 · MGSM-ru/32

~~~text
Ответь только числом.

Гюнтер пытается сосчитать мармеладки в банке. Он спрашивает у друзей, сколько, как они думают, в банке. Один говорит, 80. Другой говорит, на 20 больше, чем половина того, что сказал первый. Третий говорит, на 25 % больше, чем сказал первый. Какова их средняя догадка?
~~~

### 1.10 · XQuAD-de/57268527708984140094c8c2

~~~text
Beantworte die Frage mit einer kurzen Textstelle.

James Hutton wird oft als der erste moderne Geologe angesehen. Im Jahr 1785 präsentierte er der Royal Society of Edinburgh ein Papier mit dem Titel „Theory of the Earth“. In seinem Werk erklärte er seine Theorie, dass die Erde viel älter sein muss als bisher angenommen, um genügend Zeit für die Erosion von Bergen und für die Bildung neuer Gesteine am Meeresboden zur Verfügung zu haben, die sich wiederum zu trockenem Land entwickelten. Hutton veröffentlichte eine zweibändige Version seiner Ideen im Jahr 1795 (Band 1, Band 2).

Wie lautet die Hauptidee von James Huttons Papier?
~~~

## Блок 2

### 2.1 · FLORES-es-de/358

~~~text
Translate the passage into German.

La rueda ha modificado al mundo de formas sorprendentes. Lo más relevante que ha hecho por nosotros fue brindarnos un transporte mucho más simple y veloz. Gracias a ella hoy tenemos muchos medios de transporte, como el ferrocarril o el automóvil, entre tantos otros.
~~~

### 2.2 · MGSM-es/166

~~~text
¿Cómo resolverías el problema? Muestra el resultado al final.

Para su cumpleaños número 30, Elvira escogió una computadora nueva con muchos accesorios como obsequio. Tiene un presupuesto de €1500 que le regaló toda la familia y cree que podrá reservar algo de dinero para comprarse ropa. Va a una tienda de computadoras y elige una máquina que cuesta €1090 con pantalla, teclado y mouse. También selecciona un escáner de €157, un reproductor de CD que vale €74 y una impresora de €102. ¿Cuánto dinero le habrá sobrado para la ropa?
~~~

### 2.3 · XQuAD-de/57309921396df919000961f7

~~~text
Antwort bitte kurz anhand des Textes.

Die Bewegung, aus der die Evangelisch-methodistische Kirche (EmK) hervorgehen sollte, begann Mitte des 18. Jahrhunderts innerhalb der Church of England. Eine kleine Gruppe von Studenten, darunter John Wesley, Charles Wesley und George Whitefield, traf sich auf dem Campus der Oxford University. Sie konzentrierten sich auf das Bibelstudium, das methodische Studium der Bibel und die Führung eines heiligen Lebens. Andere Studenten verspotteten sie und sagten, sie seien der „Heilige Club“ und die „Methodisten“, die bezüglich ihrer Meinungen und ihrem disziplinierten Lebensstil sowie ihrer Bibelarbeit außergewöhnlich methodisch und detailliert waren. Schließlich gründeten die sogenannten Methodisten einzelne Gesellschaften oder Kurse für Mitglieder der Church of England, die ein religiöseres Leben führen wollten.

Wo begann die Bewegung, aus der die Evangelisch-methodistische Kirche entstand?
~~~

### 2.4 · FLORES-en-ru/358

~~~text
Переведи на русский.

The wheel has changed the world in incredible ways. The biggest thing that the wheel has done for us is given us much easier and faster transportation. It has brought us the train, the car, and many other transportation devices.
~~~

### 2.5 · MGSM-ja/166

~~~text
計算を短く説明し、最後に数値で答えてください。

エルビラは、たくさんのアクセサリと合わせ、新しいコンピューターを30歳の誕生日のプレゼントに選んだ。彼女は家族全体から1500ユーロの予算が寄付されており、彼女は服に少しお金を残せると考えている。彼女はコンピューターショップに行き、スクリーン、キーボード、マウスと合わせて1090ユーロするマシンを選ぶ。彼女はまた、157ユーロでスキャナー、CDバーナーを74ユーロ、プリンターで102ユーロで買う。彼女は衣類にいくら残すことになる？
~~~

### 2.6 · MGSM-ru/166

~~~text
Верни только одно число без пояснений.

На свой 30-й день рождения Эльвира в качестве подарка выбрала новый компьютер со множеством принадлежностей. У нее есть сумма в 1500 €, подаренная всей семьей, и она думает, что сможет оставить немного денег, чтобы купить одежду. Она идет в компьютерный магазин и выбирает компьютер стоимостью 1090 € с монитором, клавиатурой и мышью. Она также берет сканер за 157 €, устройство для записи компакт-дисков за 74 € и принтер за 102 €. Сколько денег у нее осталось на одежду?
~~~

### 2.7 · XQuAD-ru/57309921396df919000961f7

~~~text
Какой ответ следует из отрывка?

Движение, ставшее известным как Объединенная методистская церковь, возникло в середине XVIII века в рамках Англиканской церкви. Небольшая группа студентов, включая Джона и Чарльза Уэсли и Джорджа Уайтфилда, встретились во время учебы в Оксфордском университете. Они читали Библию, подробно изучали Писание и вели праведную жизнь. Другие студенты высмеивали их, называя «Клубом святош» и «Методистами» за то, с какой методичностью и исключительной скрупулезностью те подходили к изучению Библии, их убеждения и строгий образ жизни. Со временем так называемые «методисты» стали создавать отдельные общества и группы для прихожан Англиканской церкви, которые хотели вести более религиозную жизнь.

Где возникло движение, впоследствии выросшее в Объединенную методистскую церковь?
~~~

### 2.8 · FLORES-ru-es/358

~~~text
Traduce el texto al español.

Колесо невероятным образом изменило наш мир. Самое главное, что колесо сделало для нас, — подарило нам гораздо более лёгкую и быструю транспортировку. Оно дало нам поезд, автомобиль и многие другие транспортные средства.
~~~

### 2.9 · HumanEval-py/15

~~~text
Нужна функция на Python по описанию ниже. Верни полное определение.



def string_sequence(n: int) -> str:
    """ Return a string containing space-delimited numbers starting from 0 upto n inclusive.
    >>> string_sequence(0)
    '0'
    >>> string_sequence(5)
    '0 1 2 3 4 5'
    """

~~~

### 2.10 · MultiPL-E-js/15

~~~text
Нужна функция на JavaScript по описанию ниже. Верни её целиком.

//Return a string containing space-delimited numbers starting from 0 upto n inclusive.
// >>> string_sequence(0)
// "0"
// >>> string_sequence(5)
// "0 1 2 3 4 5"
function string_sequence(n){

~~~

## Блок 3

### 3.1 · XQuAD-de/5725f8f5ec44d21400f3d7b1

~~~text
Welche Antwort ergibt sich aus dem Text?

Es gab 158.349 Haushalte, von denen in 68.511 (43,3%) Kinder unter 18 Jahren lebten. In 69.284 (43,8%) Haushalten lebten zusammenlebende heterosexuelle Ehepaare und 30.547 (19,3%) waren weibliche Single-Haushalte ohne Ehemann. 11.698 (7,4%) waren männliche Single-Haushalte ohne Ehefrau. Es gab 12.843 (8,1%) unverheiratete heterosexuelle Partnerschaften und 1.388 (0,9%) gleichgeschlechtliche Ehepaare oder Partnerschaften. 35.064 Haushalte (22,1%) bestanden aus Einzelpersonen und in 12.344 (7,8%) lebten alleinstehende Personen, die 65 Jahre oder älter waren. Die durchschnittliche Haushaltsgröße betrug 3,07. Es gab 111.529 Familien (70,4% aller Haushalte); die durchschnittliche Familiengröße betrug 3,62.

In wie vielen Haushalten leben Kinder unter 18 Jahren?
~~~

### 3.2 · MGSM-es/14

~~~text
Resuelve el problema en español y da el total al final.

Melanie es vendedora a domicilio. Vendió un tercio de sus aspiradoras en la casa verde, 2 más en la casa roja y la mitad de lo que le quedaba en la casa naranja. Si a Melanie le quedan 5 aspiradoras, ¿cuántas tenía al comienzo?
~~~

### 3.3 · MultiPL-E-js/144

~~~text
//Your task is to implement a function that will simplify the expression
// x * n. The function returns true if x * n evaluates to a whole number and false
// otherwise. Both x and n, are string representation of a fraction, and have the following format,
// <numerator>/<denominator> where both numerator and denominator are positive whole numbers.
// You can assume that x, and n are valid fractions, and do not have zero as denominator.
// >>> simplify("1/5", "5/1")
// true
// >>> simplify("1/6", "2/1")
// false
// >>> simplify("7/10", "10/2")
// false
function simplify(x, n){

~~~

### 3.4 · MGSM-ru/14

~~~text
Запиши ответ цифрами без пояснений.

Мелани — коммивояжер. Она продала третью часть своих пылесосов в зеленом доме, еще 2 красному дому, и половину от того, что осталось, в оранжевом доме. Если у Мелани осталось 5 пылесосов, сколько у нее было вначале?
~~~

### 3.5 · HumanEval-py/144

~~~text

def simplify(x, n):
    """Your task is to implement a function that will simplify the expression
    x * n. The function returns True if x * n evaluates to a whole number and False
    otherwise. Both x and n, are string representation of a fraction, and have the following format,
    <numerator>/<denominator> where both numerator and denominator are positive whole numbers.

    You can assume that x, and n are valid fractions, and do not have zero as denominator.

    simplify("1/5", "5/1") = True
    simplify("1/6", "2/1") = False
    simplify("7/10", "10/2") = False
    """

~~~

### 3.6 · FLORES-es-de/66

~~~text
Übersetze den folgenden Text ins Deutsche.

Robin Uthappa obtuvo la mayor puntuación en entradas: 70 anotaciones con solo 41 bolas, al conectar 11 cuatros y 2 seises.  El rendimiento tanto de Sachin Tendulkar como de Rahul Dravid, bateadores de orden medio, fue bueno y lograron una asociación de cien anotaciones.
~~~

### 3.7 · MGSM-ja/14

~~~text
解き方と最終的な数値を日本語で示してください。

メラニーは訪問販売員です。販売中の掃除機のうち、緑の家で3分の1、赤の家で2台、オレンジの家で残数の半分を販売しました。メラニーの手元に掃除機が5台残っている場合、販売開始時点で何台持っていたことになりますか？
~~~

### 3.8 · XQuAD-ru/5725f8f5ec44d21400f3d7b1

~~~text
Прочитай текст и дай краткий ответ.

Количество домохозяйств составляло 158 349, в 68 511 из которых (43,3%) проживали дети в возрасте до 18 лет, 69 284 (43,8%) домохозяйств были представлены разнополыми супружескими парами, в 30 547 (19,3%) проживали домохозяйки без мужа, в 11 698 (7,4%) проживали домохозяева без жены. В районе насчитывалось 12 843 (8,1%) незарегистрированных разнополых гражданских брака и 1388 (0,9%) однополых пар или союзов. 35 064 домохозяйств (22,1%) состояли из одного человека и в 12 344 (7,8%) домохозяйствах проживал один человек в возрасте 65 лет и старше. Среднее число проживающих в домохозяйстве составляло 3,07* человека. Насчитывалось 111 529 семей (70,4% всех домохозяйств), средний размер семьи — 3,62 человека.

В скольких домохозяйствах проживают дети в возрасте до 18 лет?
~~~

### 3.9 · FLORES-en-ru/66

~~~text
Give a Russian translation of the following text.

Robin Uthappa made the innings highest score, 70 runs in just 41 balls by hitting 11 fours and 2 sixes. Middle order batsmen, Sachin Tendulkar and Rahul Dravid, performed well and made a hundred-run partnership.
~~~

### 3.10 · FLORES-ru-es/66

~~~text
Give a Spanish translation of the passage.

Робин Утхаппа  набрал рекордное количество очков в иннинге: 70 ранов за всего 41 подачу, отбил 11 четвёрок и 2 шестёрки. Отбивающие мячи среднего звена Сачин Тендулкар и Рахул Дравид хорошо выступили и заработали в тандеме результат в сто баллов.
~~~

## Блок 4

### 4.1 · MGSM-ru/203

~~~text
Ответь только числом.

Джози выращивает виноград на своей ферме в 10 акров. Каждый акр приносит 5 тонн винограда в год, а из каждой тонны винограда получается 2 барреля вина. Сколько баррелей вина изготавливают на ее ферме за год?
~~~

### 4.2 · FLORES-en-ru/138

~~~text
Translate the passage into Russian.

After the dam was built in 1963, the seasonal floods that would spread sediment throughout the river were halted. This sediment was necessary for creating sandbars and beaches, which served as wildlife habitats.
~~~

### 4.3 · HumanEval-py/143

~~~text
Implement the Python function below. Return its complete definition.


def words_in_sentence(sentence):
    """
    You are given a string representing a sentence,
    the sentence contains some words separated by a space,
    and you have to return a string that contains the words from the original sentence,
    whose lengths are prime numbers,
    the order of the words in the new string should be the same as the original one.

    Example 1:
        Input: sentence = "This is a test"
        Output: "is"

    Example 2:
        Input: sentence = "lets go for swimming"
        Output: "go for"

    Constraints:
        * 1 <= len(sentence) <= 100
        * sentence contains only letters
    """

~~~

### 4.4 · XQuAD-de/5728848cff5b5019007da29a

~~~text
Beantworte die Frage mit einer kurzen Textstelle.

Der Historiker Frederick W. Mote schrieb, das die Verwendung des Begriffs „soziale Klassen“ für dieses System irreführend ist und dass die Position der Personen innerhalb des Vierklassensystems kein Hinweis auf ihren tatsächlichen sozialen Einfluss und Reichtum war, sondern nur „Grade von Privilegien“ enthielt, die ihnen institutionell und rechtlich zustanden. Der Status einer Person innerhalb der Klassen war also keine Garantie ihrer Stellung, da es reiche und sozial hochstehende Chinesen gab, während es weniger reiche Mongolen und Semu als Mongolen und Semu gab, die in Armut lebten und geschunden wurden.

Es gab viele Chinesen mit welchem unerwarteten Status?
~~~

### 4.5 · FLORES-ru-es/138

~~~text
Переведи на испанский.

После строительства плотины в 1963 году сезонные паводки, распространявшие по реке отложения, прекратились. Этот осадок требовался для формирования пляжей и песчаных отмелей, являвшихся местом обитания диких животных.
~~~

### 4.6 · MGSM-ja/203

~~~text
日本語で簡潔に解き方を説明し、最後に答えを数字で書いてください。

ジョジーは10エイカーの農場でブドウを育てている。各エイカーにつき、毎年ぶどうを5トン生産できる。ブドウ1トンにつき、ワイン2バレルを製造できる。彼女の農場は毎年、何バレルのワインを製造できるか？
~~~

### 4.7 · MultiPL-E-js/143

~~~text
Implement the JavaScript function below. Return its complete definition.

//You are given a string representing a sentence,
// the sentence contains some words separated by a space,
// and you have to return a string that contains the words from the original sentence,
// whose lengths are prime numbers,
// the order of the words in the new string should be the same as the original one.
// Example 1:
// >>> words_in_sentence("This is a test")
// "is"
// Example 2:
// >>> words_in_sentence("lets go for swimming")
// "go for"
// Constraints:
// * 1 <= len(sentence) <= 100
// * sentence contains only letters
function words_in_sentence(sentence){

~~~

### 4.8 · MGSM-es/203

~~~text
Explica brevemente el cálculo y termina con el resultado.

Josie cultiva uvas en su granja de 10 acres. Cada acre produce 5 toneladas de uvas por año, y cada tonelada de uvas produce 2 barriles de vino. ¿Cuántos barriles de vino produce su granja por año?
~~~

### 4.9 · FLORES-es-de/138

~~~text
Traduce el pasaje al alemán.

Con la construcción de la presa en 1963, se frenaron las inundaciones estacionales que dejaban sedimentos a lo largo del río. Este sedimento era necesario para la formación de bancos de arena y playas, las que, a su vez, funcionaban como hábitats para la vida silvestre.
~~~

### 4.10 · XQuAD-ru/5728848cff5b5019007da29a

~~~text
Ответь на вопрос по тексту короткой фразой.

Историк Фредерик В. Мот писал, что использование термина "социальные классы" для этой системы вводит в заблуждение, и что положение людей в системе четырех классов не является показателем их реальной социальной власти и богатства, но влечет за собой "степени привилегий", на которые они имели институциональные и юридические права, так что положение человека в классах не было гарантией его положения в обществе, так как были богатые и занимающие высокое социальное положение китайцы, в то время как были менее богатые монголы и сему, которые жили в бедности и подвергались жестокому обращению.

С каким неожиданным статусом было много китайцев?
~~~

## Блок 5

### 5.1 · FLORES-ru-es/32

~~~text
Traduce el texto al español.

Структура перьев наводит на мысль, что они не использовались для полёта, а скорее для регуляции температуры и демонстрирования. Исследователи предположили, что хотя это и хвост молодого динозавра, но в образце представлено взрослое оперение, а не пух цыплёнка. Исследователи предположили, что, несмотря на то, что это хвост молодого динозавра, данный образец имеет оперение взрослой особи, а не пух цыплёнка.
~~~

### 5.2 · FLORES-es-de/32

~~~text
Translate the passage into German.

La estructura que presenta el plumaje sugiere que su función no estaba relacionada con el vuelo, sino que las usaban para regular la temperatura o como indicador de la misma. Los investigadores sostienen que, aunque se trata de la cola de un dinosaurio joven, la muestra analizada presenta rasgos del plumaje de un adulto y no de un polluelo. Las apreciaciones de los expertos fueron que, aun cuando se trata de la cola de un dinosaurio de corta edad, la muestra ilustra más el plumaje de un adulto que el de un polluelo.
~~~

### 5.3 · HumanEval-py/149

~~~text
Нужна функция на Python по описанию ниже. Верни полное определение.


def sorted_list_sum(lst):
    """Write a function that accepts a list of strings as a parameter,
    deletes the strings that have odd lengths from it,
    and returns the resulted list with a sorted order,
    The list is always a list of strings and never an array of numbers,
    and it may contain duplicates.
    The order of the list should be ascending by length of each word, and you
    should return the list sorted by that rule.
    If two words have the same length, sort the list alphabetically.
    The function should return a list of strings in sorted order.
    You may assume that all words will have the same length.
    For example:
    assert list_sort(["aa", "a", "aaa"]) => ["aa"]
    assert list_sort(["ab", "a", "aaa", "cd"]) => ["ab", "cd"]
    """

~~~

### 5.4 · MGSM-ru/40

~~~text
Верни только одно число без пояснений.

Дана может бежать со скоростью в четыре раза больше, чем идти, но она может бежать трусцой вполовину медленнее, чем бежать. Если она может бежать трусцой со скоростью 3 мили в час, сколько миль она может преодолеть за шесть часов, если треть времени она будет бежать, а две трети идти?
~~~

### 5.5 · MGSM-es/40

~~~text
¿Cómo resolverías el problema? Muestra el resultado al final.

Dana puede correr a una velocidad cuatro veces más rápido que lo que puede caminar, pero puede saltar a una velocidad que es la mitad de rápido de lo que puede correr. Si puede saltar a 3 millas por hora, ¿cuántas millas puede recorrer en seis horas si corre un tercio del tiempo y camina dos tercios del tiempo?
~~~

### 5.6 · XQuAD-ru/5727d0f73acd2414000ded14

~~~text
Какой ответ следует из отрывка?

Во время движения по прекращению инвестирования в ЮАР в конце 1980-х годов студенты-активисты установили символический "поселок из бараков" на Гарвардском дворе и заблокировали речь, которую давал вице-консул Южно-Африканской Республики – герцог Кент-Браун. Управляющая компания Гарварда неоднократно отказывалась от прекращения инвестирования, заявляя, что "операционные расходы не должны зависеть от финансово нереалистичных ограничений или нападок со стороны простодушных лиц или со стороны групп особых интересов". Тем не менее, в конечном итоге университет сократил свои капиталовложения в ЮАР на 230 миллионов долларов (из 400 млн.) в ответ на давление.

Речь какого вице-консула Южно-Африканской Республики заблокировали студенты-активисты?
~~~

### 5.7 · MultiPL-E-js/149

~~~text
Нужна функция на JavaScript по описанию ниже. Верни её целиком.

//Write a function that accepts an array of strings as a parameter,
// deletes the strings that have odd lengths from it,
// and returns the resulted array with a sorted order,
// The array is always an array of strings and never an array of numbers,
// and it may contain duplicates.
// The order of the array should be ascending by length of each word, and you
// should return the array sorted by that rule.
// If two words have the same length, sort the array alphabetically.
// The function should return an array of strings in sorted order.
// You may assume that all words will have the same length.
// For example:
// >>> list_sort(["aa", "a", "aaa"])
// ["aa"]
// >>> list_sort(["ab", "a", "aaa", "cd"])
// ["ab", "cd"]
function sorted_list_sum(lst){

~~~

### 5.8 · MGSM-ja/40

~~~text
計算を短く説明し、最後に数値で答えてください。

ダナは、徒歩の時よりも4倍の速さで走ることができますが、走る速度の半分の速さでスキップすることができます。彼女が1時間に3マイルの速度でスキップできる場合、3分の1の時間を走り、3分の2を歩くとしたら、6時間で何キロ進めますか？
~~~

### 5.9 · FLORES-en-ru/32

~~~text
Переведи на русский.

The feathers' structure suggests that they were not used in flight but rather for temperature regulation or display. The researchers suggested that, even though this is the tail of a young dinosaur, the sample shows adult plumage and not a chick's down. The researchers suggested that, even though this is the tail of a young dinosaur, the sample shows adult plumage and not a chick's down.
~~~

### 5.10 · XQuAD-de/5727d0f73acd2414000ded14

~~~text
Antwort bitte kurz anhand des Textes.

Während der „Divestment from South Africa“-Bewegung in den späten 1980ern, errichteten studentische Aktivisten eine symbolische „Barackenstadt“ auf dem Harvard Yard und blockierten eine Rede des südafrikanischen Vizekonsuls Duke Kent-Brown. Die Harvard Management Company weigerte sich wiederholt, zu desinvestieren und erklärte, dass „Betriebskosten nicht finanziell unrealistischen Einschränkungen unterliegen dürfen, und auch nicht der Nörgelei von primitiven oder besonderen Interessensgruppen ausgesetzt sein sollten“. Die Universität reduzierte als Antwort auf den Druck allerdings letztlich ihren südafrikanischen Aktienbesitz um 230 Millionen $ (von 400 Millionen $).

Die Rede wessen südafrikanischen Vizekonsuls blockierten Harvard-Studenten?
~~~

## Блок 6

### 6.1 · FLORES-en-ru/837

~~~text
Give a Russian translation of the following text.

A curry is a dish based on herbs and spices, together with either meat or vegetables. A curry can be either "dry" or "wet" depending on the amount of liquid.
~~~

### 6.2 · MultiPL-E-js/116

~~~text
//In this Kata, you have to sort an array of non-negative integers according to
// number of ones in their binary representation in ascending order.
// For similar number of ones, sort based on decimal value.
// It must be implemented like this:
// >>> sort_array([1, 5, 2, 3, 4])
// [1, 2, 3, 4, 5]
// >>> sort_array([-2, -3, -4, -5, -6])
// [-6, -5, -4, -3, -2]
// >>> sort_array([1, 0, 2, 3, 4])
// [0, 1, 2, 3, 4]
function sort_array(arr){

~~~

### 6.3 · FLORES-ru-es/837

~~~text
Give a Spanish translation of the passage.

Карри — это блюдо на основе трав и специй в сочетании с мясом или овощами. В зависимости от содержания жидкости, карри может быть "сухим" или "мокрым".
~~~

### 6.4 · MGSM-ru/93

~~~text
Запиши ответ цифрами без пояснений.

У Эмили 4 детей, которых зовут Эми, Джексон, Кори и Джеймс. Эми на 5 лет старше, чем Джексон, и на 2 года младше, чем Кори. Если Джеймсу 10 лет и он на 1 год младше Кори, то сколько лет Джексону?
~~~

### 6.5 · HumanEval-py/116

~~~text

def sort_array(arr):
    """
    In this Kata, you have to sort an array of non-negative integers according to
    number of ones in their binary representation in ascending order.
    For similar number of ones, sort based on decimal value.

    It must be implemented like this:
    >>> sort_array([1, 5, 2, 3, 4]) == [1, 2, 3, 4, 5]
    >>> sort_array([-2, -3, -4, -5, -6]) == [-6, -5, -4, -3, -2]
    >>> sort_array([1, 0, 2, 3, 4]) [0, 1, 2, 3, 4]
    """

~~~

### 6.6 · MGSM-es/93

~~~text
Resuelve el problema en español y da el total al final.

Emily tiene 4 hijos llamados Amy, Jackson, Corey y James. Amy es 5 años mayor que Jackson y 2 años menor que Corey. Si James tiene 10 años y es 1 año menor que Corey, ¿cuántos años tiene Jackson?
~~~

### 6.7 · FLORES-es-de/837

~~~text
Übersetze den folgenden Text ins Deutsche.

El curry es una receta a base de hierbas y especias y que se sirve con carne o vegetales. Podemos encontrar curry «seco» y «húmedo», en función del volumen de líquido.
~~~

### 6.8 · XQuAD-ru/572a005f1d046914007796b8

~~~text
Прочитай текст и дай краткий ответ.

Потребности выращивающих сою фермеров были использованы для обоснования многих спорных проектов в сфере транспорта, которые в настоящее время реализуются в бассейне Амазонки. Первые две автомагистрали успешно открыли дождевые леса и привели к увеличению населенных пунктов и обезлесению. Среднегодовые темпы обезлесения в период с 2000 по 2005 год (22 392 квадратных километра или 8 646 кв. миль в год) были на 18% выше, чем в предыдущие пять лет (19 018 квадратных километра или 7 343 кв. миль в год). Несмотря на то, что в период с 2004 по 2014 год вырубка лесов в бразильской Амазонии значительно сократилась, этот показатель продолжает расти и по сей день.

К чему привело создание автомагистралей в тропических лесах Амазонки?
~~~

### 6.9 · MGSM-ja/93

~~~text
解き方と最終的な数値を日本語で示してください。

エミリーはエイミー、ジャクソン、コリー、ジェームスという名前の4人の子供がいる。エイミーはジャクソンより5歳年上で、コリーより2歳若い。ジェームスが10歳で、コリーより1年若い場合、ジャクソンは何歳？
~~~

### 6.10 · XQuAD-de/572a005f1d046914007796b8

~~~text
Welche Antwort ergibt sich aus dem Text?

Die Bedürfnisse der Sojabauern wurden genutzt, um viele der umstrittenen Transportprojekte zu rechtfertigen, die derzeit im Amazonasgebiet entstehen. Die ersten beiden Autobahnen erschlossen den Regenwald erfolgreich und führten zu mehr Siedlungen und mehr Rodungen. Die durchschnittliche jährliche Abholzungsrate war von 2000 bis 2005 (22.392 km2 oder 8.646 Quadratmeilen pro Jahr) 18% höher als in den letzten fünf Jahren (19.018 km2 oder 7.343 Quadratmeilen pro Jahr). Obwohl die Waldrodung im brasilianischen Amazonasgebiet zwischen 2004 und 2014 deutlich zurückgegangen ist, ist sie insgesamt bis heute gestiegen.

Wozu führte der Bau von Autobahnen im Amazonas-Regenwald?
~~~

## Блок 7

### 7.1 · MGSM-ja/23

~~~text
日本語で簡潔に解き方を説明し、最後に答えを数字で書いてください。

ビリーはDVDを売ります。彼は火曜日に8人のお客様がいます。彼の最初の3人のお客様はそれぞれ1枚のDVDを購入します。彼の翌日の2人の顧客は2枚のDVDをそれぞれ購入しました。の最後の3人のお客様はDVDを購入しません。ビリーは火曜日に何枚のDVDを売りましたか？
~~~

### 7.2 · FLORES-ru-es/347

~~~text
Переведи на испанский.

Показатель pH определяется степенью насыщенности ионами водорода (H в pH) исследуемого химического соединения. Ионы водорода — это протоны, от которых отделены электроны (атомы водорода состоят из одного протона и одного электрона).
~~~

### 7.3 · MGSM-es/23

~~~text
Explica brevemente el cálculo y termina con el resultado.

Billy vende DVD. El martes recibe 8 clientes. Sus primeros 3 clientes compran un DVD cada uno. Los siguientes 2 clientes compran 2 DVD cada uno. Los últimos 3 clientes no compran ningún DVD. ¿Cuántos DVD vendió Billy el martes?
~~~

### 7.4 · FLORES-es-de/347

~~~text
Traduce el pasaje al alemán.

El número de iones de hidrógeno (la H en pH) presentes en el producto químico analizado determina su nivel de pH. Los átomos de hidrógeno están formados por un protón y un electrón. Por ello, un ion de hidrógeno es el resultado de despojar a un protón de su electrón.
~~~

### 7.5 · FLORES-en-ru/347

~~~text
Translate the passage into Russian.

The pH level is indicated by the amount of Hydrogen (the H in pH) ions in the tested chemical. Hydrogen ions are protons that had their electrons stripped off them (since Hydrogen atoms consist of one proton and one electron).
~~~

### 7.6 · MultiPL-E-js/80

~~~text
Implement the JavaScript function below. Return its complete definition.

//You are given a string s.
// Your task is to check if the string is hapjs or not.
// A string is hapjs if its length is at least 3 and every 3 consecutive letters are distinct
// For example:
// >>> is_happy("a")
// false
// >>> is_happy("aa")
// false
// >>> is_happy("abcd")
// true
// >>> is_happy("aabb")
// false
// >>> is_happy("adb")
// true
// >>> is_happy("xyy")
// false
function is_happy(s){

~~~

### 7.7 · HumanEval-py/80

~~~text
Implement the Python function below. Return its complete definition.


def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    For example:
    is_happy(a) => False
    is_happy(aa) => False
    is_happy(abcd) => True
    is_happy(aabb) => False
    is_happy(adb) => True
    is_happy(xyy) => False
    """

~~~

### 7.8 · XQuAD-ru/572855973acd2414000df925

~~~text
Ответь на вопрос по тексту короткой фразой.

В ведении университета находится ряд академических учреждений и программ, не считая его факультеты с базовым циклом обучения и аспирантуры. В его ведении находятся Экспериментальные школы Чикагского университета (частные дневные школы для учеников начальных классов и дошкольные учреждения), Ортогенная школа имени Сони Шенкман (программа стационарной реабилитации для лиц с поведенческими и эмоциональными проблемами), а также четыре общественных чартерных школы на Южной стороне Чикаго под управлением университетского Института городского образования. Кроме того, Дневная школа Гайд-парка, школа для студентов с пониженной обучаемостью, содержит подразделение в кампусе Чикагского университета. С 1983 года Чикагский университет осуществляет Проект по улучшению преподавания математики в школах, программу по математике, используемую в городских начальных и средних школах. Университет ведет программу под названием Совет по углубленным исследованиям в области общественных и гуманитарных наук, в рамках которой проводятся междисциплинарные семинары для обеспечения форума для аспирантов, профессорско-преподавательского состава и приглашенных ученых, где они могут представлять проводимые научные работы. Также в ведении университета находится Издательство Чикагского университета, крупнейшее университетское издательство в Соединенных Штатах Америки.

Как называется частная дневная школа для учеников начальных классов, которая находится в ведении университета?
~~~

### 7.9 · MGSM-ru/23

~~~text
Ответь только числом.

Билли продает DVD-диски. Во вторник у него 8 покупателей. Его первые 3 покупателя покупают по одному DVD-диску каждый. Его следующие 2 покупателя покупают по 2 DVD-диска каждый. Его последние 3 покупателя не покупают DVD-диски. Сколько DVD-дисков Билли продал во вторник?
~~~

### 7.10 · XQuAD-de/572855973acd2414000df925

~~~text
Beantworte die Frage mit einer kurzen Textstelle.

Die Universität unterhält neben ihren Bachelorprogrammen und Graduiertenschulen eine Vielzahl von akademischen Einrichtungen und Programmen. Sie betreibt die University of Chicago Laboratory Schools (eine private Tagesschule für Schüler vom Kindergarten bis zum 12. Schuljahr und eine Kindertagesbetreuung), die Sonia Shankman Orthogenic School (ein stationäres Behandlungsprogramm für Personen mit Verhaltensauffälligkeiten und seelischen Problemen) und vier öffentliche Charterschulen im Chicagoer Stadtteil South Side, die vom Urban Education Institute der Universität verwaltet werden. Außerdem hat die Hyde Park Day School, eine Schule für Schüler mit Lernbehinderungen, einen Standort auf dem Campus der University of Chicago. Seit 1983 unterhält die University of Chicago das University of Chicago School Mathematics Project, ein Mathematikprogramm, das in städtischen Grund- und Sekundarschulen verwendet wird. Die Universität betreibt ein Programm namens Council on Advanced Studies in the Social Sciences and Humanities, welches interdisziplinäre Workshops organisiert, um Graduiertenstudenten, Lehrenden und Gastdozenten ein Forum zu bieten, in dem sie in Arbeit befindliche wissenschaftliche Werke vorstellen können. Die Universität betreibt auch die University of Chicago Press, den größten Universitätsverlag in den USA.

Wie heißt die private Tagesschule für Schüler vom Kindergarten bis zum 12. Schuljahr, die die Universität betreibt?
~~~

## Блок 8

### 8.1 · FLORES-es-de/938

~~~text
Translate the passage into German.

La capital de Moldavia es Chişinău. Su lengua regional es el rumano, aunque el ruso también es muy hablado. Moldavia es una república compuesta por muchas etnias, entre las que se han suscitado conflictos de esa índole.
~~~

### 8.2 · MGSM-es/172

~~~text
¿Cómo resolverías el problema? Muestra el resultado al final.

Jake recorre el Museo de entomología. Ve 80 arañas con 8 patas cada una, 90 insectos con 6 patas cada uno y 3 invertebrados mutantes raros con 10 patas cada uno. ¿Cuántas patas ve Jake en total?
~~~

### 8.3 · XQuAD-de/572648e8dd62a815002e8079

~~~text
Antwort bitte kurz anhand des Textes.

Mit einer Größe von etwa 1 Millimeter (0,039 Zoll) bis 1,5 Meter (4,9 Fuß) sind Rippenquallen die größten nicht-kolonialen Tiere, die Zilien („Haare“) als ihre wichtigste Fortbewegungsmethode verwenden. Die meisten Arten verfügen über acht Streifen, die Kammreihen genannt werden. Sie verlaufen über die Gesamtlänge ihres Körpers und weisen kammartige Zilienbänder auf, die als „Ctene“ bezeichnet werden. Sie sind entlang der Kammreihen gestapelt, so dass die Kämme beim Schlagen der Zilien den unteren Kamm berühren. Der griechische Name der Rippenquallen „Ctenophora“ bedeutet „Kammtragende“ und stammt von dem Wort κτείς (Grundform κτεν-) ab, was „Kamm“ bedeutet. Das griechische Suffix -φορος bedeutet „tragen“.

Was bedeutet der Name Ctenophora im Griechischen?
~~~

### 8.4 · FLORES-en-ru/938

~~~text
Переведи на русский.

The capital of Moldova is Chişinău. The local language is Romanian, but Russian is widely used. Moldova is a multi-ethnic republic that has suffered from ethnic conflict.
~~~

### 8.5 · MGSM-ja/172

~~~text
計算を短く説明し、最後に数値で答えてください。

ジェイクは昆虫博物館まで歩いている。彼は8本足の蜘蛛を80匹、6本足の虫を90匹、それぞれ10本の足がある希少な変異体の無脊椎動物を見る。ジェイクは全部で何本の足を見る？
~~~

### 8.6 · MGSM-ru/172

~~~text
Верни только одно число без пояснений.

Джейк прогуливается по энтомологическому музею. Он видит 80 пауков с 8 ногами каждый, 90 насекомых с 6 ногами каждое и 3 редких беспозвоночных мутанта с 10 ногами каждый. Сколько всего ног видит Джейк?
~~~

### 8.7 · XQuAD-ru/572648e8dd62a815002e8079

~~~text
Какой ответ следует из отрывка?

Обладая размерами от 1 миллиметра (0,039 дюйма) до 1,5 метра (4,9 фута) гребневики являются крупнейшими неколониальными животными, которые используют реснички («волоски») в качестве основного способа локомоции. Большинство видов имеют восемь пластинок, называемых рядами гребных пластинок, которые простираются по всей длине тела и имеют полосы из ресничек наподобие гребенки, называемые «ктены», сложенные вдоль гребней так, чтобы при ударе ресничек каждый гребень касался гребня ниже. Название «ктенофора» (гребневик) означает «носящие гребень», от греческого κτείς (корень κτεν-) — «гребень» и греческого суффикса -φορος, что означает «носить».

Что означает ктенофора по-гречески?
~~~

### 8.8 · FLORES-ru-es/938

~~~text
Traduce el texto al español.

Столицей Молдовы является Кишинёв. Местный язык — румынский, но русский также широко распространён. Молдова — многонациональная республика, ставшая жертвой этнического конфликта.
~~~

### 8.9 · HumanEval-py/95

~~~text
Нужна функция на Python по описанию ниже. Верни полное определение.


def check_dict_case(dict):
    """
    Given a dictionary, return True if all keys are strings in lower
    case or all keys are strings in upper case, else return False.
    The function should return False is the given dictionary is empty.
    Examples:
    check_dict_case({"a":"apple", "b":"banana"}) should return True.
    check_dict_case({"a":"apple", "A":"banana", "B":"banana"}) should return False.
    check_dict_case({"a":"apple", 8:"banana", "a":"apple"}) should return False.
    check_dict_case({"Name":"John", "Age":"36", "City":"Houston"}) should return False.
    check_dict_case({"STATE":"NC", "ZIP":"12345" }) should return True.
    """

~~~

### 8.10 · MultiPL-E-js/95

~~~text
Нужна функция на JavaScript по описанию ниже. Верни её целиком.

//Given an object, return true if all keys are strings in lower
// case or all keys are strings in upper case, else return false.
// The function should return false is the given object is empty.
// Examples:
// >>> check_dict_case({"a": "apple", "b": "banana"})
// true
// >>> check_dict_case({"a": "apple", "A": "banana", "B": "banana"})
// false
// >>> check_dict_case({"a": "apple", 8: "banana", "a": "apple"})
// false
// >>> check_dict_case({"Name": "John", "Age": "36", "City": "Houston"})
// false
// >>> check_dict_case({"STATE": "NC", "ZIP": "12345"})
// true
function check_dict_case(dict){

~~~

## Блок 9

### 9.1 · XQuAD-de/56e1a0dccd28a01900c67a2f

~~~text
Welche Antwort ergibt sich aus dem Text?

Es ist verlockend zu denken, dass Funktionsprobleme viel umfassender sind als Entscheidungsprobleme. Dies ist jedoch nicht der Fall, da Funktionsprobleme als Entscheidungsprobleme umformuliert werden können. So kann beispielsweise die Multiplikation zweier Integerwerte als Dreiermenge (a, b, c) ausgedrückt werden, so dass die Beziehung a × b = c gilt. Die Entscheidung, ob ein bestimmtes Tripel zu dieser Menge gehört, entspricht der Lösung des Problems der Multiplikation zweier Zahlen.

Wenn zwei ganze Zahlen multipliziert werden und einen Wert ausgeben, wie heißt dann diese Ausdrucksmenge?
~~~

### 9.2 · MGSM-es/180

~~~text
Resuelve el problema en español y da el total al final.

Lloyd gana $10 por hora en clases particulares de matemática. Dio clases particulares 5 horas durante la primera semana y 8 horas durante la segunda semana. ¿Cuánto ganó las dos primeras semanas?
~~~

### 9.3 · MultiPL-E-js/83

~~~text
//Given a positive integer n, return the count of the numbers of n-digit
// positive integers that start or end with 1.
function starts_one_ends(n){

~~~

### 9.4 · MGSM-ru/180

~~~text
Запиши ответ цифрами без пояснений.

Ллойд зарабатывает 10 $ в час репетиторством по математике. Он занимался 5 часов в первую неделю и 8 часов во вторую. Сколько он заработал за первые две недели?
~~~

### 9.5 · HumanEval-py/83

~~~text

def starts_one_ends(n):
    """
    Given a positive integer n, return the count of the numbers of n-digit
    positive integers that start or end with 1.
    """

~~~

### 9.6 · FLORES-es-de/713

~~~text
Übersetze den folgenden Text ins Deutsche.

Goma es un punto turístico de la República Democrática del Congo, en el límite este, próxima a Ruanda. En 2002, la lava del volcán Nyiragongo destruyó Goma y dejó gran parte de sus calles sumergidas, especialmente en el centro de la ciudad.
~~~

### 9.7 · MGSM-ja/180

~~~text
解き方と最終的な数値を日本語で示してください。

ロイドは算数の講師で1時間に10ドル稼ぐ。彼は最初の週、5時間教えて、次の週8時間教えた。彼は最初の2週間いくら稼いだか？
~~~

### 9.8 · XQuAD-ru/56e1a0dccd28a01900c67a2f

~~~text
Прочитай текст и дай краткий ответ.

Это склоняет к мысли, что понятие функциональных задач гораздо богаче, чем понятие задачи принятия решения. Однако на самом деле это не так, поскольку функциональные задачи могут быть переформулированы в задачи принятия решения. Например, умножение двух целых чисел может быть выражено как набор троек (a, b, c), при этом выполняется соотношение a × b = c. Решение, является ли данная тройка членом этого множества, соответствует решению задачи умножения двух чисел.

Если два целых числа умножить и вывести значение, как называется этот набор выражений?
~~~

### 9.9 · FLORES-en-ru/713

~~~text
Give a Russian translation of the following text.

Goma is a tourist city of the Democratic Republic of Congo in the extreme east near Rwanda. In 2002 Goma was destroyed by lava from the Nyiragongo volcano which buried most of the town’s streets, particularly the town centre.
~~~

### 9.10 · FLORES-ru-es/713

~~~text
Give a Spanish translation of the passage.

Гома – это туристический город на самом востоке  Демократической Республики Конго, на границе с Руандой. В 2002 году город Гома был разрушен лавой вулкана Ньирагонго, которая похоронила под собой большую часть городских улиц, особенно центральную часть города.
~~~

## Блок 10

### 10.1 · MGSM-ru/92

~~~text
Ответь только числом.

У Джен в три раза больше домашних животных, чем у Марсии. У Марсии на два домашних животных больше, чем у Синди. Если у Синди четыре домашних животных, сколько всего домашних животных у них троих?
~~~

### 10.2 · FLORES-en-ru/279

~~~text
Translate the passage into Russian.

Deputy Inspector General D K Arya said, "We have arrested five persons who raped the Swiss woman and recovered her mobile and laptop". The accused are named as Baba Kanjar, Bhutha Kanjar, Rampro Kanjar, Gaza Kanjar and Vishnu Kanjar.
~~~

### 10.3 · HumanEval-py/47

~~~text
Implement the Python function below. Return its complete definition.



def median(l: list):
    """Return median of elements in the list l.
    >>> median([3, 1, 2, 4, 5])
    3
    >>> median([-10, 4, 6, 1000, 10, 20])
    15.0
    """

~~~

### 10.4 · XQuAD-de/56dfb5777aa994140058e021

~~~text
Beantworte die Frage mit einer kurzen Textstelle.

Nachdem er Edisons Firma verlassen hatte, verbündete sich Tesla 1886 mit zwei Geschäftsleuten, Robert Lane und Benjamin Vail, die sich bereit erklärten, ein Elektrikunternehmen in Teslas Namen, Tesla Electric Light & Manufacturing zu finanzieren. Das Unternehmen installierte Lichtbogenbeleuchtungssysteme, die von Tesla entworfen wurden, und besaß auch Entwürfe für Lichtmaschinenkommutatoren, die ersten Patente, die Tesla in den USA angemeldet hatte.

Mit wem verbündete sich Tesla 1886?
~~~

### 10.5 · FLORES-ru-es/279

~~~text
Переведи на испанский.

Заместитель генерального инспектора Д. К. Арья заявил: "Мы арестовали пять человек, изнасиловавших швейцарку, и вернули ее мобильный телефон и ноутбук". Обвиняемые имеют имена Баба Канджар, Бхута Канджар, Рампро Канджар и Вишну Канджар.
~~~

### 10.6 · MGSM-ja/92

~~~text
日本語で簡潔に解き方を説明し、最後に答えを数字で書いてください。

ジャンにはマルシアの3倍の数のペットを飼っています。マルシアはシンディーよりも2匹多くペットを飼っています。もしシンディーが4匹のペットを飼っているなら、3人は全部で何匹のペットを飼っていますか？
~~~

### 10.7 · MultiPL-E-js/47

~~~text
Implement the JavaScript function below. Return its complete definition.

//Return median of elements in the array l.
// >>> median([3, 1, 2, 4, 5])
// 3
// >>> median([-10, 4, 6, 1000, 10, 20])
// 15.0
function median(l){

~~~

### 10.8 · MGSM-es/92

~~~text
Explica brevemente el cálculo y termina con el resultado.

Jan tiene tres veces más mascotas que Marcia. Marcia tiene dos mascotas más que Cindy. Si Cindy tiene cuatro mascotas, ¿cuántas mascotas tienen en total los tres?
~~~

### 10.9 · FLORES-es-de/279

~~~text
Traduce el pasaje al alemán.

El inspector general adjunto, D.K. Arya, declaró: «Hemos puesto bajo arresto a cinco individuos que abusaron de la mujer suiza y recuperamos su teléfono móvil y su computadora portátil». Baba, Bhutha, Rampro, Gaza y Vishnu Kanjar son los imputados.
~~~

### 10.10 · XQuAD-ru/56dfb5777aa994140058e021

~~~text
Ответь на вопрос по тексту короткой фразой.

После ухода из компании Эдисона Тесла сотрудничал с двумя бизнесменами в 1886 году, Робертом Лейном и Бенджамином Вейлом, которые согласились финансировать компанию электроосвещения от имени Теслы, Tesla Electric Light & Manufacturing. Компания устанавливала системы освещения на основе электрической дуговой подсветки, разработанные Теслой, а также имела проекты коммутаторов динамо-машин - первые патенты, выданные Тесле в США.

С кем сотрудничал Тесла в 1886 году?
~~~

## Блок 11

### 11.1 · FLORES-ru-es/609

~~~text
Traduce el texto al español.

В этом активном транспортном движении каждый тем или иным образом связан c системой транспорта, основанной на персональных автомобилях, и поддерживает её. В настоящее время наука указывает, что огромная углеводородная экономика повлияла на одно из стабильных состояний биосферы, которое поддерживало эволюцию человечества на протяжении последних двух миллионов лет.
~~~

### 11.2 · FLORES-es-de/609

~~~text
Translate the passage into German.

En esta lanzadera de traslado dinámico, todos están de algún modo conectados con un sistema de transporte basado en el uso de automóviles privados, y lo sostienen. Actualmente, los científicos sostienen que esta economía masiva del carbono ha privado a la biosfera de uno de sus estados regulares que ha contribuido con la evolución de la humanidad por los últimos dos millones de años.
~~~

### 11.3 · HumanEval-py/14

~~~text
Нужна функция на Python по описанию ниже. Верни полное определение.

from typing import List


def all_prefixes(string: str) -> List[str]:
    """ Return list of all prefixes from shortest to longest of the input string
    >>> all_prefixes('abc')
    ['a', 'ab', 'abc']
    """

~~~

### 11.4 · MGSM-ru/197

~~~text
Верни только одно число без пояснений.

200 фунтов моркови нужно распределить между 40 ресторанами в одном городе. Каждый ресторан должен получить 2 фунта моркови. Сколько фунтов моркови не будет использовано?
~~~

### 11.5 · MGSM-es/197

~~~text
¿Cómo resolverías el problema? Muestra el resultado al final.

En una ciudad determinada, se distribuirán 200 libras de zanahorias a 40 restaurantes. Cada restaurante debe recibir 2 libras de zanahorias. ¿Cuántas libras de zanahoria no se usarán?
~~~

### 11.6 · XQuAD-ru/56f8ca289b226e1400dd1009

~~~text
Какой ответ следует из отрывка?

Позднее был найден лист бумаги, на котором Лютер оставил свою последнюю запись. Запись была сделана на латинском языке, помимо записи «Мы попрошайки», которую он написал на немецком языке.

Какая часть последней записи была написана на немецком языке?
~~~

### 11.7 · MultiPL-E-js/14

~~~text
Нужна функция на JavaScript по описанию ниже. Верни её целиком.

//Return array of all prefixes from shortest to longest of the input string
// >>> all_prefixes("abc")
// ["a", "ab", "abc"]
function all_prefixes(string){

~~~

### 11.8 · MGSM-ja/197

~~~text
計算を短く説明し、最後に数値で答えてください。

ある町で、200ポンドの人参が40件のレストランに配布されようとしている。それぞれのレストランは2ポンドの人参を受け取ることになっている。配布されずに残る人参は何ポンドか？
~~~

### 11.9 · FLORES-en-ru/609

~~~text
Переведи на русский.

In this dynamic transport shuttle everyone is somehow connected with, and supporting, a transport system based on private cars. Science now indicates that this massive carbon economy has dislodged the biosphere from one of its stable states that has supported human evolution for the past two million years.
~~~

### 11.10 · XQuAD-de/56f8ca289b226e1400dd1009

~~~text
Antwort bitte kurz anhand des Textes.

Später wurde ein Stück Papier entdeckt, auf dem Luther seine letzte Schrift verfasst hatte. Der Text war in Lateinisch geschrieben, abgesehen von den Worten „Wir sind Bettler”, welche er auf Deutsch niederschrieb.

Welcher Teil von Luthers letzter Schrift war auf Deutsch?
~~~

## Блок 12

### 12.1 · FLORES-en-ru/95

~~~text
Give a Russian translation of the following text.

Local authorities are warning residents in the vicinity of the plant to stay indoors, turn off air-conditioners and not to drink tap water. According to Japan's nuclear agency, radioactive caesium and iodine has been identified at the plant.
~~~

### 12.2 · MultiPL-E-js/11

~~~text
//Input are two strings a and b consisting only of 1s and 0s.
// Perform binary XOR on these inputs and return result also as a string.
// >>> string_xor("010", "110")
// "100"
function string_xor(a, b){

~~~

### 12.3 · FLORES-ru-es/95

~~~text
Give a Spanish translation of the passage.

Местные власти предупреждают жителей, проживающих поблизости от станции, о необходимости оставаться в помещениях, выключить кондиционеры и не пить воду из-под крана. Согласно ядерному управлению Японии, на заводе были обнаружены радиоактивный цезий и йод.
~~~

### 12.4 · MGSM-ru/71

~~~text
Запиши ответ цифрами без пояснений.

Джуди преподает у 5 танцевальных классов каждый день в будние дни и у 8 классов в субботу. Если в каждом классе 15 учеников и она берет по 15,00 $ с ученика, сколько денег она зарабатывает за 1 неделю?
~~~

### 12.5 · HumanEval-py/11

~~~text
from typing import List


def string_xor(a: str, b: str) -> str:
    """ Input are two strings a and b consisting only of 1s and 0s.
    Perform binary XOR on these inputs and return result also as a string.
    >>> string_xor('010', '110')
    '100'
    """

~~~

### 12.6 · MGSM-es/71

~~~text
Resuelve el problema en español y da el total al final.

Judy enseña 5 clases de baile, todos los días de la semana y 8 clases los sábados. Si en cada clase hay 15 alumnos y ella cobra $15,00 por alumno, ¿cuánto dinero recauda en 1 semana?
~~~

### 12.7 · FLORES-es-de/95

~~~text
Übersetze den folgenden Text ins Deutsche.

El gobierno local advierte a quienes residen en las cercanías de la planta que no salgan de sus hogares, mantengan apagados los aires acondicionados y no consuman agua del grifo. Según ha informado la agencia nuclear de Japón, se ha encontrado cesio y iodo radioactivos en la planta.
~~~

### 12.8 · XQuAD-ru/57107d73b654c5140001f920

~~~text
Прочитай текст и дай краткий ответ.

﻿Религиозные войны, возобновившиеся в 1620 годах, завершились поражением гугенотов, которые лишились политических и военных привилегий. Религиозные положения Нантского эдикта оставались в силе до начала правления Людовика XIV. Он продолжил преследование гугенотов, а впоследствии издал Эдикт Фонтенбло (1685 год), который фактически объявлял протестантизм незаконным на территории Франции и вынуждал гугенотов перейти в католичество. Хотя почти три четверти протестантов были убиты или подчинились, около 500,000 гугенотов бежали из страны к началу XVIII века [нет источника].

Сколько гугенотов покинули Францию к началу XVIII века?
~~~

### 12.9 · MGSM-ja/71

~~~text
解き方と最終的な数値を日本語で示してください。

ジュディは、平日は毎日5つのダンスのクラスを教えており、土曜日は8クラス教えています。もしも各クラスに15人の生徒がおり、1人に$15請求しているとしたら、彼女は1週間でいくら稼ぎますか？
~~~

### 12.10 · XQuAD-de/57107d73b654c5140001f920

~~~text
Welche Antwort ergibt sich aus dem Text?

Erneute Religionskriege in den 1620er Jahren führten dazu, dass die politischen und militärischen Privilegien der Hugenotten in Folge ihrer Niederlage aufgehoben wurden. Die religiösen Bestimmungen des Edikts von Nantes blieben für sie bis zur Herrschaft von Ludwig XIV. bestehen, der ihre Verfolgung schrittweise verschärfte, bis er das Edikt von Fontainebleau (1685) erließ, das jegliche rechtliche Anerkennung von Protestantismus in Frankreich abschaffte und die Hugenotten zur Konvertierung zwang. Obwohl beinahe drei Viertel letztendlich getötet wurden oder sich unterwarfen, waren bis zum frühen 18. Jahrhundert ungefähr 500.000 Hugenotten aus Frankreich geflohen[Literaturangabe benötigt].

Wie viele Hugenotten flohen aus Frankreich bis zum 18. Jahrhundert?
~~~
