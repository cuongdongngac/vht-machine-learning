---
title: "Chương 11: Naive Bayes classifier"
description: "Chương 11: Naive Bayes classifier — quy tắc Bayes, giả thiết độc lập, Gaussian/Multinomial/Bernoulli naive Bayes, ví dụ Bắc hay Nam, lọc email rác, thảo luận."
---

# Chương 11: Naive Bayes classifier

## 11.1 Naive Bayes classifier {#naive-bayes}

Xét các bài toán phân lớp với $C$ class khác nhau.

Thay vì tìm ra chính xác label của mỗi điểm dữ liệu $\mathbf{x} \in \mathbb{R}^d$, ta có thể đi tìm xác suất để đầu ra đó rơi vào mỗi class: $p(y = c|\mathbf{x})$, hoặc viết gọn thành $p(c|\mathbf{x})$.

Biểu thức này được hiểu là xác suất để đầu ra là class $c$ biết rằng đầu vào là vector $\mathbf{x}$.

Biểu thức này, nếu tính được, có thể giúp xác định class của mỗi điểm dữ liệu bằng cách chọn ra class có xác suất rơi vào cao nhất:

$$c = \argmax_{c\in\{1,\dots,C\}} p(c|\mathbf{x}) \tag{11.1}$$

Biểu thức trong dấu argmax ở (11.1) nhìn chung khó có cách tính trực tiếp.

Thay vào đó, quy tắc Bayes thường được sử dụng:

$$c = \argmax_c p(c|\mathbf{x}) = \argmax_c \frac{p(\mathbf{x}|c)p(c)}{p(\mathbf{x})} = \argmax_c p(\mathbf{x}|c)p(c) \tag{11.2}$$

Dấu bằng thứ hai xảy ra theo quy tắc Bayes, dấu bằng thứ ba xảy ra vì $p(\mathbf{x})$ ở mẫu số không phụ thuộc vào $c$.

Tiếp tục quan sát, $p(c)$ có thể được hiểu là xác suất để một điểm *bất kỳ* rơi vào class $c$.

Nếu training set lớn, nó có thể được xác định bằng maximum likelihood estimation (MLE)–là tỉ lệ giữa số điểm thuộc class $c$ và số điểm trong training set.

Nếu training set nhỏ, giá trị này có thể được ước lượng bằng maximum a posteriori (MAP).

Cách thứ nhất thường được sử dụng nhiều hơn.

Thành phần còn lại $p(\mathbf{x}|c)$, tức phân phối của các điểm dữ liệu trong class $c$, thường rất khó tính toán vì $\mathbf{x}$ là một biến ngẫu nhiên nhiều chiều.

Để có thể ước lượng được phân phối đó, training set phải rất lớn.

Để giúp cho việc tính toán được đơn giản, người ta thường giả sử rằng các thành phần của biến ngẫu nhiên $\mathbf{x}$ là độc lập với nhau khi đã biết $c$:

$$p(\mathbf{x}|c) = p(x_1, x_2, \dots, x_d|c) = \prod_{i=1}^d p(x_i|c) \tag{11.3}$$

Giả thiết các chiều của dữ liệu độc lập với nhau là quá chặt và trên thực tế, ít khi tìm được dữ liệu mà các thành phần hoàn toàn độc lập với nhau.

Tuy nhiên, giả thiết *ngây thơ* (*naive*) này đôi khi mang lại những kết quả tốt bất ngờ.

Giả thiết về sự độc lập của các chiều dữ liệu này được gọi là naive Bayes.

Cách xác định label của dữ liệu dựa trên giả thiết này có tên là naive Bayes classifier (NBC).

NBC, nhờ vào tính đơn giản một cách *ngây thơ*, có tốc độ huấn luyện và kiểm thử rất nhanh.

Việc này giúp nó mang lại hiệu quả cao trong các bài toán large-scale.

Ở bước huấn luyện, các phân phối $p(c)$ và $p(x_i|c), i = 1, \dots, d$ sẽ được xác định dựa vào dữ liệu huấn luyện.

Việc xác định các giá trị này có thể dựa vào MLE hoặc MAP.

Ở bước kiểm thử, label của một điểm dữ liệu mới $\mathbf{x}$ được xác định bởi

$$c = \argmax_{c\in\{1,\dots,C\}} p(c)\prod_{i=1}^d p(x_i|c) \tag{11.4}$$

Khi $d$ lớn và các xác suất nhỏ, biểu thức ở vế phải của (11.4) là một số rất nhỏ, khi tính toán có thể gặp sai số.

Để giải quyết việc này, (11.4) thường được viết lại dưới dạng tương đương bằng cách lấy log của vế phải:

$$c = \argmax_{c\in\{1,\dots,C\}} \left(\log(p(c)) + \sum_{i=1}^d \log(p(x_i|c))\right) \tag{11.5}$$

Việc này không ảnh hưởng tới kết quả vì log là một hàm đồng biến trên tập các số dương.

Sự đơn giản của NBC mang lại hiệu quả đặc biệt trong các bài toán phân loại văn bản, ví dụ bài toán lọc tin nhắn hoặc email rác.

Trong phần sau của chương này, chúng ta cùng xây dựng một bộ lọc email rác tiếng Anh đơn giản.

Cả việc huấn luyện và kiểm thử của NBC là cực kỳ nhanh khi so với các phương pháp phân loại phức tạp khác.

Việc giả sử các thành phần trong dữ liệu là độc lập với nhau khiến cho việc tính toán mỗi phân phối $p(x_i|c)$ không mất nhiều thời gian.

Việc tính toán $p(x_i|c)$ phụ thuộc vào loại dữ liệu.

Có ba loại phân bố xác suất thường được sử dụng phổ biến là Gaussian naive Bayes, multinomial naive Bayes, và Bernoulli Naive.

Chúng ta cùng xem xét từng loại.

## 11.2 Các phân phối thường dùng trong NBC {#cac-phan-phoi}

### 11.2.1 Gaussian naive Bayes

Mô hình này được sử dụng chủ yếu trong loại dữ liệu mà các thành phần là các biến liên tục.

Với mỗi chiều dữ liệu $i$ và một class $c$, $x_i$ tuân theo một phân phối chuẩn có kỳ vọng $\mu_{ci}$ và phương sai $\sigma_{ci}^2$:

$$p(x_i|c) = p(x_i|\mu_{ci}, \sigma_{ci}^2) = \frac{1}{\sqrt{2\pi\sigma_{ci}^2}} \exp\left(-\frac{(x_i - \mu_{ci})^2}{2\sigma_{ci}^2}\right) \tag{11.6}$$

Trong đó, bộ tham số $\theta = \{\mu_{ci}, \sigma_{ci}^2\}$ được xác định bằng MLE dựa trên các điểm trong training set thuộc class $c$.

### 11.2.2 Multinomial naive Bayes

Mô hình này chủ yếu được sử dụng trong phân loại văn bản mà vector đặc trưng được xây dựng dựa trên ý tưởng bag of words (BoW).

Lúc này, mỗi văn bản được biểu diễn bởi một vector có độ dài $d$ chính là số từ trong từ điển.

Giá trị của thành phần thứ $i$ trong mỗi vector chính là số lần từ thứ $i$ xuất hiện trong văn bản đó.

Khi đó, $p(x_i|c)$ tỉ lệ với tần suất từ thứ $i$ (hay đặc trưng thứ $i$ cho trường hợp tổng quát) xuất hiện trong các văn bản của class $c$.

Giá trị này có thể được tính bằng

$$\lambda_{ci} = p(x_i|c) = \frac{N_{ci}}{N_c} \tag{11.7}$$

Trong đó:

- $N_{ci}$ là tổng số lần từ thứ $i$ xuất hiện trong các văn bản của class $c$. Nó chính là tổng của tất cả các đặc trưng thứ $i$ của các vector đặc trưng ứng với class $c$.
- $N_c$ là tổng số từ (kể cả lặp) xuất hiện trong class $c$. Nói cách khác, nó bằng tổng độ dài của toàn bộ các văn bản thuộc vào class $c$. Có thể suy ra rằng $N_c = \sum_{i=1}^d N_{ci}$, từ đó $\sum_{i=1}^d \lambda_{ci} = 1$. Ở đây $d$ là số từ trong từ điển.

Cách tính này có một hạn chế là nếu có một từ mới chưa bao giờ xuất hiện trong class $c$ thì biểu thức (11.7) sẽ bằng không, dẫn đến vế phải của (11.4) bằng không bất kể các giá trị còn lại có lớn thế nào (xem thêm ví dụ ở mục sau).

Để giải quyết việc này, một kỹ thuật được gọi là *Laplace smoothing* được áp dụng:

$$\hat{\lambda}_{ci} = \frac{N_{ci} + \alpha}{N_c + d\alpha} \tag{11.8}$$

với $\alpha$ là một số dương, thường bằng 1, để tránh trường hợp tử số bằng không.

Mẫu số được cộng với $d\alpha$ để đảm bảo tổng xác suất $\sum_{i=1}^d \hat{\lambda}_{ci} = 1$.

Như vậy, mỗi class $c$ sẽ được mô tả bởi một bộ các số dương có tổng bằng 1: $\hat{\lambda}_c = \{\hat{\lambda}_{c1}, \dots, \hat{\lambda}_{cd}\}$.

### 11.2.3 Bernoulli Naive Bayes

Mô hình này được áp dụng cho các loại dữ liệu mà mỗi thành phần là một giá trị nhị phân–bằng 0 hoặc 1.

Ví dụ, cũng với loại văn bản nhưng thay vì đếm tổng số lần xuất hiện của một từ trong văn bản, ta chỉ cần quan tâm từ đó có xuất hiện hay không.

Khi đó, $p(x_i|c)$ được tính bằng:

$$p(x_i|c) = p(i|c)x_i + (1 - p(i|c))(1 - x_i) \tag{11.9}$$

với $p(i|c)$ có thể được hiểu là xác suất từ thứ $i$ xuất hiện trong các văn bản của class $c$.

## 11.3 Ví dụ {#vi-du}

### 11.3.1 Bắc hay Nam

Giả sử trong training set có các văn bản d1, d2, d3, d4 như trong [Bảng 11.1](#bang-11-1).

Mỗi văn bản này thuộc vào một trong hai lớp: B (*Bắc*) hoặc N (*Nam*).

Hãy xác định lớp của văn bản d5.

<div id="bang-11-1">

**Bảng 11.1**: Ví dụ về nội dung của các văn bản trong bài toán Bắc hay Nam

<table>
<thead><tr><th></th><th>Văn bản</th><th>Nội dung</th><th>Lớp</th></tr></thead>
<tbody>
<tr><td rowspan="4">Tập huấn luyện</td><td>d1</td><td>hanoi pho chaolong hanoi</td><td>B</td></tr>
<tr><td>d2</td><td>hanoi buncha pho omai</td><td>B</td></tr>
<tr><td>d3</td><td>pho banhgio omai</td><td>B</td></tr>
<tr><td>d4</td><td>saigon hutiu banhbo pho</td><td>N</td></tr>
<tr><td>Kiểm thử</td><td>d5</td><td>hanoi hanoi buncha hutiu</td><td>?</td></tr>
</tbody>
</table>

</div>

Ta có thể dự đoán rằng d5 thuộc class *Bắc*.

Bài toán này có thể được giải quyết bằng NBC sử dụng multinomial Naive Bayes hoặc Bernoulli naive Bayes.

Chúng ta sẽ cùng làm ví dụ với mô hình thứ nhất và triển khai code cho cả hai mô hình.

Việc mô hình nào tốt hơn phụ thuộc vào mỗi bài toán.

Chúng ta có thể thử cả hai để chọn ra mô hình tốt hơn.

Nhận thấy rằng ở đây có hai lớp B và N, ta cần đi tìm $p(\mathrm{B})$ và $p(\mathrm{N})$ dựa trên tần số xuất hiện của mỗi class trong tập training.

Ta sẽ có

$$p(\mathrm{B}) = \frac{3}{4}, \quad p(\mathrm{N}) = \frac{1}{4} \tag{11.10}$$

Tập hợp toàn bộ các từ trong các văn bản, hay còn gọi là từ điển, là

$$V = \{\text{hanoi, pho, chaolong, buncha, omai, banhgio, saigon, hutiu, banhbo}\}$$

Tổng cộng số phần tử trong từ điển là $|V| = 9$.

<FigRef figs="11.1">Hình 11.1</FigRef> minh họa quá trình huấn luyện và kiểm thử cho bài toán này khi sử dụng Multinomial naive Bayes, trong đó Laplace smoothing được sử dụng với $\alpha = 1$.

Chú ý, hai giá trị tìm được $1.5 \times 10^{-4}$ và $1.75 \times 10^{-5}$ không phải là hai xác suất cần tìm mà chỉ là hai đại lượng **tỉ lệ thuận** với hai xác suất đó.

Để tính cụ thể, ta có thể làm như sau

$$p(\mathrm{B}|\mathrm{d}5) = \frac{1.5 \times 10^{-4}}{1.5 \times 10^{-4} + 1.75 \times 10^{-5}} \approx 0.8955, \quad p(\mathrm{N}|\mathrm{d}5) = 1 - p(\mathrm{B}|\mathrm{d}5) \approx 0.1045 \tag{11.11}$$

Như vậy xác suất để d5 rơi vào class B là 89.55%, vào class N là 10.45%.

Bạn đọc có thể tự tính với ví dụ khác: d6 = pho hutiu banhbo.

Nếu tính toán đúng, ta sẽ thu được

$$p(\mathrm{B}|\mathrm{d}6) \approx 0.29, \quad p(\mathrm{N}|\mathrm{d}6) \approx 0.71 \tag{11.12}$$

và suy ra d6 thuộc vào class N.

<figure id="fig-11-1">
  <img src="/figures/ch11/fig-11-1.jpg" alt="Hình 11.1 Minh họa NBC với Multinomial naive Bayes">
  <figcaption><strong>Hình 11.1:</strong> Minh họa NBC với Multinomial naive Bayes cho bài toán <em>Bắc hay Nam</em>.</figcaption>
</figure>

### 11.3.2 Naive Bayes Classifier với thư viện scikit-learn

Để kiểm tra lại các phép tính toán phía trên, chúng ta cùng giải quyết bài toán này bằng scikit-learn.

Ở đây, dữ liệu huấn luyện và kiểm thử đã được đưa về dạng vector đặc trưng sử dụng BoW.

```python
from __future__ import print_function
from sklearn.naive_bayes import MultinomialNB
import numpy as np
# train data
d1 = [2, 1, 1, 0, 0, 0, 0, 0, 0]
d2 = [1, 1, 0, 1, 1, 0, 0, 0, 0]
d3 = [0, 1, 0, 0, 1, 1, 0, 0, 0]
d4 = [0, 1, 0, 0, 0, 0, 1, 1, 1]
train_data = np.array([d1, d2, d3, d4])
label = np.array(['B', 'B', 'B', 'N'])
# test data
d5 = np.array([[2, 0, 0, 1, 0, 0, 0, 1, 0]])
d6 = np.array([[0, 1, 0, 0, 0, 0, 0, 1, 1]])
## call MultinomialNB
model = MultinomialNB()
# training
model.fit(train_data, label)

# test
print('Predicting class of d5:', str(model.predict(d5)[0]))
print('Probability of d6 in each class:', model.predict_proba(d6))
```

Kết quả:

```text
Predicting class of d5: B
Probability of d6 in each class: [[ 0.29175335  0.70824665]]
```

Kết quả này nhất quán với những kết quả được tính bằng tay ở trên.

Nếu sử dụng Bernoulli naive Bayes, chúng ta cần thay đổi một chút về feature vector.

Lúc này, các giá trị khác không sẽ đều được đưa về 1 vì ta chỉ quan tâm đến việc từ đó có xuất hiện trong văn bản hay không.

```python
from __future__ import print_function
from sklearn.naive_bayes import BernoulliNB
import numpy as np
# train data
d1 = [1, 1, 1, 0, 0, 0, 0, 0, 0]
d2 = [1, 1, 0, 1, 1, 0, 0, 0, 0]
d3 = [0, 1, 0, 0, 1, 1, 0, 0, 0]
d4 = [0, 1, 0, 0, 0, 0, 1, 1, 1]
train_data = np.array([d1, d2, d3, d4])
label = np.array(['B', 'B', 'B', 'N']) # 0 - B, 1 - N
# test data
d5 = np.array([[1, 0, 0, 1, 0, 0, 0, 1, 0]])
d6 = np.array([[0, 1, 0, 0, 0, 0, 0, 1, 1]])


## call MultinomialNB
model = BernoulliNB()
# training
model.fit(train_data, label)

# test
print('Predicting class of d5:', str(model.predict(d5)[0]))
print('Probability of d6 in each class:', model.predict_proba(d6))
```

Kết quả:

```text
Predicting class of d5: B
Probability of d6 in each class: [[ 0.16948581  0.83051419]]
```

Ta thấy rằng, với bài toán nhỏ này, cả hai mô hình đều cho kết quả giống nhau (xác suất tìm được khác nhau nhưng không ảnh hưởng tới quyết định cuối cùng).

### 11.3.3 Naive Bayes Classifier cho bài toán spam filtering

Tiếp theo, chúng ta cùng làm việc với một bộ cơ sở dữ liệu lớn hơn.

Dữ liệu trong ví dụ này được lấy trong *Exercise 6: Naive Bayes–Machine Learning, Andrew Ng* (<https://goo.gl/kbzR3d>).

Trong ví dụ này, dữ liệu đã được xử lý, và là một tập con của cơ sở dữ liệu *Ling-Spam dataset* (<https://goo.gl/whHCd9>).

**Mô tả dữ liệu** Tập dữ liệu này bao gồm tổng cộng 960 email tiếng Anh, được tách thành training set và test set theo tỉ lệ 700:260 với 50% trong mỗi tập là các spam email.

Dữ liệu trong cơ sở dữ liệu này đã được xử lý khá đẹp.

Các quy tắc xử lý như sau[^1]:

1. **Loại bỏ *stop words*:** Những từ xuất hiện thường xuyên như 'and', 'the', 'of', v.v. được loại bỏ vì chúng xuất hiện ở cả hai loại, không ảnh hưởng nhiều đến việc quyết định.
2. **Lemmatization:** Những từ có cùng gốc được đưa về cùng loại. Ví dụ, 'include', 'includes', 'included' đều được đưa chung về 'include'. Tất cả các từ cũng đã được đưa về dạng ký tự thường (không phải HOA).
3. **Loại bỏ *non-words*:** các chữ số, dấu câu, và các ký tự đặc biệt đã được loại bỏ.

Dưới đây là một ví dụ của một email không phải spam, **trước khi được xử lý**.

```text
Subject: Re: 5.1344 Native speaker intuitions

The discussion on native speaker intuitions has been extremely interesting, but
I worry that my brief intervention may have muddied the waters. I take it that
there are a number of separable issues. The first is the extent to which a
native speaker is likely to judge a lexical string as grammatical or
ungrammatical per se. The second is concerned with the relationships between
syntax and interpretation (although even here the distinction may not be
entirely clear cut).
```

và **sau khi được xử lý**:

```text
re native speaker intuition discussion native speaker intuition extremely
interest worry brief intervention muddy waters number separable issue first
extent native speaker likely judge lexical string grammatical ungrammatical
per se second concern relationship between syntax interpretation although
even here distinction entirely clear cut
```

Và dưới đây là một ví dụ về spam email **sau khi được xử lý**.

```text
financial freedom follow financial freedom work ethic extraordinary desire earn
least per month work home special skills experience required train personal
support need ensure success legitimate homebase income opportunity put back
control finance life ve try opportunity past fail live promise
```

Chúng ta thấy rằng trong đoạn này có các từ như: *financial, extraordinary, earn, opportunity*, v.v. là những từ thường thấy trong các email spam.

Trong ví dụ này, chúng ta sẽ sử dụng Multinomial Naive Bayes.

Để cho bài toán được đơn giản hơn, chúng ta sẽ tiếp tục sử dụng dữ liệu đã được xử lý, có thể được download tại <https://goo.gl/CSMxHU>.

Trong folder sau khi giải nén, chúng ta sẽ thấy các file:

```text
test-features.txt
test-labels.txt
train-features-50.txt
train-features-100.txt
train-features-400.txt
train-features.txt
train-labels-50.txt
train-labels-100.txt
train-labels-400.txt
train-labels.txt
```

tương ứng với các file chứa dữ liệu của training set và test set.

File `train-features-50.txt` chứa dữ liệu của training set thu gọn với chỉ tổng cộng 50 email.

Mỗi file `labels.txt` chứa nhiều dòng, mỗi dòng là một ký tự 0 hoặc 1 thể hiện email là *non-spam* hoặc *spam*.

Mỗi file `features.txt` chứa nhiều dòng, mỗi dòng có 3 số, chẳng hạn:

```text
1 564 1
1 19 2
```

Trong đó, số đầu tiên là chỉ số của email, bắt đầu từ 1; số thứ hai là thứ tự của từ trong từ điển (tổng cộng 2500 từ); số thứ ba là số lượng của từ đó trong email đang xét.

Dòng đầu tiên nói rằng trong email thứ nhất, từ thứ 564 trong từ điển xuất hiện một lần.

Cách lưu dữ liệu như thế này giúp tiết kiệm bộ nhớ vì một email thường không chứa hết tất cả các từ trong từ điển mà chỉ chứa một lượng nhỏ, ta chỉ cần lưu các giá trị khác không.

Nếu biểu diễn mỗi email bằng một vector hàng có độ dài bằng độ dài từ điển (2500) thì dòng thứ nhất nói rằng đặc trưng thứ 564 của vector này bằng 1.

Tương tự, đặc trưng thứ 19 của vector này bằng 2.

Nếu không xuất hiện, các thành phần khác được mặc định bằng 0.

Dựa trên các thông tin này, chúng ta có thể tiến hành lập trình với thư viện sklearn.

**Khai báo thư viện và đường dẫn tới files:**

```python
from __future__ import print_function
import numpy as np
from scipy.sparse import coo_matrix # for sparse matrix
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score # for evaluating results
# data path and file name
path = 'ex6DataPrepared/'
train_data_fn = 'train-features.txt'
test_data_fn = 'test-features.txt'
train_label_fn = 'train-labels.txt'
test_label_fn = 'test-labels.txt'
```

Tiếp theo ta cần viết hàm số đọc dữ liệu từ file `data_fn` với label tương ứng được lưu trong `label_fn`.

Chú ý rằng số lượng từ trong từ điển là 2500.

Dữ liệu sẽ được lưu trong một ma trận mà mỗi hàng là một vector đặc trưng của email.

Ma trận này là một ma trận sparse nên chúng ta sẽ sử dụng hàm `scipy.sparse.coo_matrix`.

```python
nwords = 2500

def read_data(data_fn, label_fn):
    ## read label_fn
    with open(path + label_fn) as f:
        content = f.readlines()
    label = [int(x.strip()) for x in content]

    ## read data_fn
    with open(path + data_fn) as f:
        content = f.readlines()
    # remove '\n' at the end of each line
    content = [x.strip() for x in content]

    dat = np.zeros((len(content), 3), dtype = int)

    for i, line in enumerate(content):
        a = line.split(' ')
        dat[i, :] = np.array([int(a[0]), int(a[1]), int(a[2])])

    # remember to -1 at coordinate since we're in Python
    data = coo_matrix((dat[:, 2], (dat[:, 0] - 1, dat[:, 1] - 1)),\
            shape=(len(label), nwords))
    return (data, label)
```

Đoạn code dưới đây giúp lấy dữ liệu huấn luyện và kiểm thử, sau đó tiến hành phân lớp sử dụng `MultinomialNB`.

```python
(train_data, train_label)  =  read_data(train_data_fn, train_label_fn)
(test_data, test_label)  =  read_data(test_data_fn, test_label_fn)

clf = MultinomialNB()
clf.fit(train_data, train_label)

y_pred = clf.predict(test_data)
print('Training size = %d, accuracy = %.2f%%' % \
    (train_data.shape[0],accuracy_score(test_label, y_pred)*100))
```

Kết quả:

```text
Training size = 700, accuracy = 98.08%
```

Vậy là có tới 98.08% các email được phân loại đúng.

Chúng ta tiếp tục thử với các bộ dữ liệu training nhỏ hơn.

```python
train_data_fn = 'train-features-100.txt'
train_label_fn = 'train-labels-100.txt'
test_data_fn = 'test-features.txt'
test_label_fn = 'test-labels.txt'

(train_data, train_label)  =  read_data(train_data_fn, train_label_fn)
(test_data, test_label)  =  read_data(test_data_fn, test_label_fn)
clf = MultinomialNB()
clf.fit(train_data, train_label)
y_pred = clf.predict(test_data)
print('Training size = %d, accuracy = %.2f%%' % \
    (train_data.shape[0],accuracy_score(test_label, y_pred)*100))

train_data_fn = 'train-features-50.txt'
train_label_fn = 'train-labels-50.txt'
test_data_fn = 'test-features.txt'
test_label_fn = 'test-labels.txt'

(train_data, train_label)  =  read_data(train_data_fn, train_label_fn)
(test_data, test_label)  =  read_data(test_data_fn, test_label_fn)
clf = MultinomialNB()
clf.fit(train_data, train_label)
y_pred = clf.predict(test_data)
print('Training size = %d, accuracy = %.2f%%' % \
    (train_data.shape[0],accuracy_score(test_label, y_pred)*100))
```

Kết quả:

```text
Training size = 100, accuracy = 97.69%
Training size = 50, accuracy = 97.31%
```

Ta thấy rằng thậm chí khi training set là rất nhỏ, 50 email tổng cộng, kết quả đạt được đã rất ấn tượng.

Nếu bạn muốn tiếp tục thử mô hình `BernoulliNB`:

```python
clf = BernoulliNB(binarize = .5)
clf.fit(train_data, train_label)
y_pred = clf.predict(test_data)
print('Training size = %d, accuracy = %.2f%%' % \
    (train_data.shape[0],accuracy_score(test_label, y_pred)*100))
```

Kết quả:

```text
Training size = 50, accuracy = 69.62%
```

Ta thấy rằng trong bài toán này, `MultinomialNB` hoạt động hiệu quả hơn.

## 11.4 Thảo luận {#thao-luan}

### 11.4.1 Tóm tắt

- Naive Bayes classifiers (NBC) thường được sử dụng trong các bài toán phân loại văn bản.
- NBC có thời gian huấn luyện và kiểm thử rất nhanh. Điều này có được là do giả sử về tính độc lập giữa các thành phần.
- Nếu giả sử về tính độc lập được thoả mãn (dựa vào bản chất của dữ liệu), NBC được cho là cho kết quả tốt hơn so với support vector machine (Phần VIII) và logistic regression (Chương 14) khi có ít dữ liệu huấn luyện.
- NBC có thể hoạt động với các vector đặc trưng mà một phần là liên tục (sử dụng Gaussian Naive Bayes), phần còn lại ở dạng rời rạc (sử dụng Multinomial hoặc Bernoulli). Chính sự độc lập giữa các đặc trưng khiến NBC có khả năng này.
- Khi sử dụng Multinomial Naive Bayes, Laplace smoothing thường được sử dụng để tránh trường hợp một từ trong dữ liệu kiểm thử chưa xuất hiện trong training set.
- Source code trong chương này có thể được tìm thấy [tại đây](https://github.com/tiepvupsu/ebookML_src/tree/master/src/nbc).

### 11.4.2 Đọc thêm

1. *Text Classification and Naive Bayes - Stanford* (<https://goo.gl/HcefLX>).
2. *6 Easy Steps to Learn Naive Bayes Algorithm (with code in Python)* (<https://goo.gl/odQaaY>).

[^1]: Bạn đọc có thể tham khảo thư viện NLTK (<http://www.nltk.org/>) cho các công việc xử lý dữ liệu này.
