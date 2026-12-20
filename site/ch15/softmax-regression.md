---
title: "Chương 15: Softmax regression"
description: "Chương 15: Softmax regression — hàm softmax, cross entropy, hàm mất mát và tối ưu, ví dụ Python, MNIST, thảo luận."
---

# Chương 15: Softmax regression

Các bài toán phân lớp thực tế thường có rất nhiều lớp dữ liệu. Như đã thảo luận trong Chương 14, các bộ phân lớp nhị phân tuy có thể kết hợp được với nhau để giải quyết các bài toán này, chúng vẫn có những hạn chế nhất định. Trong chương này, một phương pháp mở rộng của logistic regression có tên là *softmax regression* sẽ được giới thiệu nhằm khắc phục những hạn chế đã đề cập. Một lần nữa, mặc dù trong tên có chứa từ “regression”, softmax regression được sử dụng cho các bài toán phân lớp. Nó cũng chính là một trong những thành phần phổ biến nhất trong các bộ phân lớp hiện nay.

## 15.1 Giới thiệu {#gioi-thieu}

Với bài toán phân lớp nhị phân sử dụng logistic regression, đầu ra của neural network là một số thực trong khoảng $(0, 1)$, đóng vai trò như là xác suất để đầu vào thuộc một trong hai lớp. Ý tưởng này cũng có thể mở rộng cho bài toán phân lớp đa lớp, ở đó có $C$ node ở output layer và giá trị mỗi node đóng vai trò như xác suất để đầu vào rơi vào lớp tương ứng. Như vậy, các đầu ra này liên kết với nhau qua việc chúng đều là các số dương và có tổng bằng một. Mô hình softmax regression thảo luận trong chương này đảm bảo tính chất đó.

Nhắc lại kỹ thuật *one-vs-rest* được trình bày trong chương trước được biểu diễn dưới dạng neural network như trong <FigRef figs="15.1">Hình 15.1</FigRef>. *Output layer* màu đỏ có thể phân tách thành hai *sublayer* và mỗi thành phần của *sublayer* thứ hai $a_i$ chỉ phụ thuộc vào thành phần tương ứng ở *sublayer* thứ nhất $z_i$ thông qua hàm sigmoid $a_i = \sigma(z_i)$. Các giá trị đầu ra $a_i$ đều là các số dương nhưng vì không có ràng buộc giữa chúng, tổng của chúng có thể là một số dương bất kỳ.

Chú ý rằng các mô hình linear regression, PLA, và logistic regression chỉ có một node ở output layer. Trong các trường hợp đó, tham số mô hình chỉ là một vector $\mathbf{w}$. Trong trường hợp output layer có nhiều hơn một node, tham số mô hình sẽ là tập hợp tham số $\mathbf{w}_i$ ứng với từng node. Lúc này, ta có một *ma trận trọng số* (*weight matrix*) $\mathbf{W} = [\mathbf{w}_1, \mathbf{w}_2, \dots, \mathbf{w}_C]$, mỗi cột ứng với một node ở output layer.

<figure id="fig-15-1">
  <img src="/figures/ch15/fig-15-1.jpg" alt="Hình 15.1 Phân lớp đa lớp với logistic regression và one-vs-rest">
  <figcaption><strong>Hình 15.1:</strong> Phân lớp đa lớp với logistic regression và one-vs-rest.</figcaption>
</figure>

## 15.2 Softmax function {#softmax-function}

### 15.2.1 Công thức của Softmax function

Chúng ta cần một mô hình xác suất sao cho với mỗi input $\mathbf{x}$, $a_i$ thể hiện xác suất để input đó rơi vào lớp thứ $i$. Vậy điều kiện cần là các $a_i$ phải dương và tổng của chúng bằng một. Ngoài ra, ta sẽ thêm một điều kiện cũng rất tự nhiên nữa, đó là giá trị $z_i = \mathbf{w}_i^T\mathbf{x}$ càng lớn thì xác suất dữ liệu rơi vào lớp thứ $i$ càng cao. Điều kiện cuối này chỉ ra rằng ta cần một quan hệ đồng biến ở đây.

Chú ý rằng $z_i$ có thể nhận giá trị cả âm và dương vì nó là một tổ hợp tuyến tính của các thành phần của vector đặc trưng $\mathbf{x}$. Một hàm số khả vi đơn giản có thể chắc chắn biến $z_i$ thành một giá trị dương, và hơn nữa, đồng biến, là hàm $\exp(z_i) = e^{z_i}$. Điều kiện khả vi để thuận lợi cho việc sử dụng đạo hàm cho việc tối ưu. Điều kiện cuối cùng, tổng các $a_i$ bằng một có thể được đảm bảo nếu

$$a_i = \frac{\exp(z_i)}{\sum_{j=1}^C \exp(z_j)}, \quad \forall i = 1, 2, \dots, C \tag{15.1}$$

Mối quan hệ này, với mỗi $a_i$ phụ thuộc vào tất cả các $z_i$, thoả mãn tất cả các điều kiện đã xét: dương, tổng bằng một, giữ được thứ tự của $z_i$. Hàm số này được gọi là *softmax function*. Lúc này, ta có thể coi rằng

$$p(y_k = i \mid \mathbf{x}_k; \mathbf{W}) = a_i \tag{15.2}$$

Trong đó, $p(y = i \mid \mathbf{x}; \mathbf{W})$ được hiểu là xác suất để một điểm dữ liệu $\mathbf{x}$ rơi vào lớp thứ $i$ nếu biết tham số mô hình là ma trận trọng số $\mathbf{W}$. <FigRef figs="15.2">Hình 15.2</FigRef> thể hiện mô hình softmax regression dưới dạng neural network.

<figure id="fig-15-2">
  <img src="/figures/ch15/fig-15-2.jpg" alt="Hình 15.2 Mô hình softmax regression dưới dạng neural network">
  <figcaption><strong>Hình 15.2:</strong> Mô hình softmax regression dưới dạng neural network.</figcaption>
</figure>

Sự khác nhau giữa mô hình này và mô hình one-vs-rest nằm ở chỗ nó có các liên kết giữa mọi node của hai *sublayer* màu đỏ.

### 15.2.2 Softmax function trong Python

Dưới đây là một đoạn code thực hiện hàm softmax. Đầu vào là một ma trận với mỗi *hàng* là một vector $\mathbf{z}$, đầu ra cũng là một ma trận mà mỗi *hàng* có giá trị là $\mathbf{a} = \text{softmax}(\mathbf{z})$. Các giá trị của $\mathbf{z}$ còn được gọi là *scores*.

```python
import numpy as np
def softmax(Z):
    """
    Compute softmax values for each sets of scores in V.
    each column of V is a set of scores.
    Z: a numpy array of shape (N, C)
    return a numpy array of shape (N, C)
    """
    e_Z = np.exp(Z)
    A = e_Z / e_Z.sum(axis = 1, keepdims = True)
    return A
```

### 15.2.3 Một vài ví dụ

<FigRef figs="15.3">Hình 15.3</FigRef> mô tả một vài ví dụ về mối quan hệ giữa đầu vào và đầu ra của hàm softmax. Hàng trên màu xanh nhạt thể hiện các scores $z_i$ với giả sử rằng số lớp dữ liệu là ba. Hàng dưới màu đỏ nhạt thể hiện các giá trị đầu ra $a_i$ của hàm softmax.

<figure id="fig-15-3">
  <img src="/figures/ch15/fig-15-3.jpg" alt="Hình 15.3 Một số ví dụ về đầu vào và đầu ra của hàm softmax">
  <figcaption><strong>Hình 15.3:</strong> Một số ví dụ về đầu vào và đầu ra của hàm softmax.</figcaption>
</figure>

Có một vài quan sát như sau:

- Cột 1: Nếu các $z_i$ bằng nhau (bằng 2 hoặc một số bất kỳ), thì các $a_i$ cũng bằng nhau và bằng $1/3$.
- Cột 2: Nếu giá trị lớn nhất trong các $z_i$ là $z_1$ vẫn bằng 2, thì mặc dù xác suất tương ứng $a_1$ vẫn là lớn nhất, nó đã thay đổi lên hơn 0.5. Sự chênh lệch ở đầu ra là đáng kể, nhưng thứ tự tương ứng không thay đổi.
- Cột 3: Khi các giá trị $z_i$ là âm thì các giá trị $a_i$ vẫn là dương và thứ tự vẫn được đảm bảo.
- Cột 4: Nếu $z_1 = z_2$, thì $a_1 = a_2$.

Bạn đọc có thể thử với các giá trị khác trực tiếp trên trình duyệt tại <https://goo.gl/pKxQYc>, phần Softmax.

### 15.2.4 Phiên bản ổn định hơn của softmax function

Khi một trong các $z_i$ quá lớn, việc tính toán $\exp(z_i)$ có thể gây ra hiện tượng *tràn số* (*overflow*), ảnh hưởng lớn tới kết quả của hàm softmax. Có một cách khắc phục hiện tượng này bằng cách dựa trên quan sát

$$\frac{\exp(z_i)}{\sum_{j=1}^C \exp(z_j)} = \frac{\exp(-c)\exp(z_i)}{\exp(-c)\sum_{j=1}^C \exp(z_j)} = \frac{\exp(z_i - c)}{\sum_{j=1}^C \exp(z_j - c)} \tag{15.3}$$

với $c$ là một hằng số bất kỳ. Vậy một phương pháp đơn giản giúp khắc phục hiện tượng overflow là trừ tất cả các $z_i$ đi một giá trị đủ lớn. Trong thực nghiệm, giá trị đủ lớn này thường được chọn là $c = \max_i z_i$. Vậy chúng ta có thể sửa đoạn code cho hàm `softmax` phía trên bằng cách trừ mỗi hàng của ma trận đầu vào `Z` đi giá trị lớn nhất trong hàng đó. Ta có phiên bản ổn định hơn là `softmax_stable`.[^1]

```python
def softmax_stable(Z):
    """
    Compute softmax values for each sets of scores in Z.
    each row of Z is a set of scores.
    """
    # Z = Z.reshape(Z.shape[0], -1)
    e_Z = np.exp(Z - np.max(Z, axis = 1, keepdims = True))
    A = e_Z / e_Z.sum(axis = 1, keepdims = True)
    return A
```

## 15.3 Hàm mất mát và phương pháp tối ưu {#ham-mat-mat}

### 15.3.1 Cross entropy

Đầu ra của softmax network không còn là một giá trị biểu thị lớp cho dữ liệu mà đã trở thành một vector ở dạng one-hot với chỉ một phần tử bằng 1 tại vị trí tương ứng với lớp đó (tính từ 1), các phần tử còn lại bằng 0.

Với mỗi đầu vào $\mathbf{x}$, đầu ra tương ứng qua softmax network sẽ là vector $\mathbf{a} = \text{softmax}(\mathbf{W}^T\mathbf{x})$; đầu ra này được gọi là *đầu ra dự đoán*. Trong khi đó, *đầu ra thực sự* của nó là một vector ở dạng one-hot.

Hàm mất mát của softmax regression được xây dựng dựa trên bài toán tối thiểu sự khác nhau giữa *đầu ra dự đoán* $\mathbf{a}$ và *đầu ra thực sự* $\mathbf{y}$ (ở dạng one-hot). Khi cả hai là các vector thể hiện xác suất, khoảng cách giữa chúng thường được đo bằng một đại lượng được gọi là *cross entropy*. *Một đặc điểm nổi bật của đại lượng này là nếu cố định một vector xác suất, giá trị của nó đạt giá trị nhỏ nhất khi hai vector xác suất bằng nhau, và rất lớn khi hai vector đó lệch nhau nhiều.*

Cross entropy giữa hai vector phân phối $\mathbf{p}$ và $\mathbf{q}$ rời rạc được định nghĩa bởi

$$H(\mathbf{p}, \mathbf{q}) = -\sum_{i=1}^C p_i\log q_i \tag{15.4}$$

<FigRef figs="15.4">Hình 15.4</FigRef> thể hiện rõ ưu điểm của hàm cross entropy so với hàm bình phương khoảng cách Euclid. Đây là ví dụ trong trường hợp $C = 2$ và $p_1$ lần lượt nhận các giá trị 0.5, 0.1 và 0.8. Chú ý rằng $p_2 = 1 - p_1$. Có hai nhận xét quan trọng sau đây:

1. Giá trị nhỏ nhất của cả hai hàm số đạt được khi $q = p$ tại hoành độ các điểm màu lục.

<figure id="fig-15-4">
  <img src="/figures/ch15/fig-15-4.jpg" alt="Hình 15.4 So sánh hàm cross entropy và hàm bình phương khoảng cách">
  <figcaption><strong>Hình 15.4:</strong> So sánh giữa hàm cross entropy và hàm bình phương khoảng cách. Các điểm màu lục thể hiện các giá trị nhỏ nhất của mỗi hàm.</figcaption>
</figure>

2. Quan trọng hơn, hàm cross entropy nhận giá trị rất cao (tức mất mát rất cao) khi $q$ ở xa $p$. Trong khi đó, sự chênh lệch giữa các mất mát ở gần hay xa nghiệm của hàm bình phương khoảng cách $(q - p)^2$ là ít đáng kể hơn. Về mặt tối ưu, hàm cross entropy sẽ cho nghiệm *gần* với $p$ hơn vì những nghiệm ở xa bị *trừng phạt rất nặng*.

Hai tính chất trên đây khiến cho cross entropy được sử dụng rộng rãi khi tính khoảng cách giữa hai phân phối xác suất. Tiếp theo, chúng ta sẽ chứng minh nhận định sau.

*Cho $\mathbf{p} \in \mathbb{R}^C_+$ là một vector với các thành phần dương và tổng bằng 1. Bài toán tối ưu*

$$\mathbf{q} = \operatorname*{arg min}_{\mathbf{q}} H(\mathbf{p}, \mathbf{q})$$

*thoả mãn:*

$$\sum_{i=1}^C q_i = 1; q_i > 0$$

*có nghiệm $\mathbf{q} = \mathbf{p}$.*

Bài toán này có thể giải quyết bằng phương pháp nhân tử Lagrange (xem Phụ lục A).

Lagrangian của bài toán này là

$$\mathcal{L}(q_1, q_2, \dots, q_C, \lambda) = -\sum_{i=1}^C p_i\log(q_i) + \lambda\left(\sum_{i=1}^C q_i - 1\right)$$

Ta cần giải hệ phương trình

$$\nabla_{q_1, \dots, q_C, \lambda}\mathcal{L}(q_1, \dots, q_C, \lambda) = 0 \Leftrightarrow \begin{cases} -\frac{p_i}{q_i} + \lambda = 0, & i = 1, \dots, C \\ q_1 + q_2 + \cdots + q_C = 1 \end{cases}$$

Từ phương trình thứ nhất ta có $p_i = \lambda q_i$. Vì vậy, $1 = \sum_{i=1}^C p_i = \lambda\sum_{i=1}^C q_i = \lambda \Rightarrow \lambda = 1$. Điều này tương đương với $q_i = p_i, \forall i$. <span class="qed">$\square$</span>

<CalloutBox type="note" title="Chú ý">

1. *Hàm cross entropy không có tính đối xứng $H(\mathbf{p}, \mathbf{q}) \ne H(\mathbf{q}, \mathbf{p})$. Điều này có thể dễ dàng nhận ra ở việc các thành phần của $\mathbf{p}$ trong công thức (15.4) có thể nhận giá trị bằng 0, trong khi đó các thành phần của $\mathbf{q}$ phải là dương vì $\log(0)$ không xác định. Chính vì vậy, khi sử dụng cross entropy trong các bài toán phân lớp, $\mathbf{p}$ là đầu ra thực sự vì nó là một vector ở dạng one-hot, $\mathbf{q}$ là đầu ra dự đoán. Trong các thành phần thể hiện xác suất của $\mathbf{q}$, không có thành phần nào tuyệt đối bằng 1 hoặc tuyệt đối bằng 0 (do hàm exp luôn trả về một giá trị dương).*
2. *Khi $\mathbf{p}$ là một vector ở dạng one-hot, giả sử chỉ có $p_c = 1$, khi đó biểu thức cross entropy trở thành $-\log(q_c)$. Biểu thức này đạt giá trị nhỏ nhất nếu $q_c = 1$, điều này là không khả thi vì nghiệm này không thuộc miền xác định của bài toán. Tuy nhiên, giá trị cross entropy tiệm cận tới 0 khi $q_c$ tiến đến 1. Điều này xảy ra khi $z_c$ rất rất lớn so với các $z_i$ còn lại.*

</CalloutBox>

### 15.3.2 Xây dựng hàm mất mát

Trong trường hợp có $C$ lớp dữ liệu, *mất mát* giữa đầu ra dự đoán và đầu ra thực sự của một điểm dữ liệu $\mathbf{x}_i$ với label (one-hot) $\mathbf{y}_i$ được tính bởi

$$J_i(\mathbf{W}) \triangleq J(\mathbf{W}; \mathbf{x}_i, \mathbf{y}_i) = -\sum_{j=1}^C y_{ji}\log(a_{ji}) \tag{15.5}$$

với $y_{ji}$ và $a_{ji}$ lần lượt là phần tử thứ $j$ của vector xác suất $\mathbf{y}_i$ và $\mathbf{a}_i$. Nhắc lại rằng đầu ra $\mathbf{a}_i$ phụ thuộc vào đầu vào $\mathbf{x}_i$ và ma trận trọng số $\mathbf{W}$. Tới đây, nếu để ý rằng chỉ có đúng một $j$ sao cho $y_{ji} = 1, \forall i$, biểu thức (15.5) chỉ còn lại một số hạng tương ứng với giá trị $j$ đó. Để tránh việc sử dụng quá nhiều ký hiệu, chúng ta giả sử rằng $y_i$ là nhãn của điểm dữ liệu $\mathbf{x}_i$ (các nhãn là các số tự nhiên từ 1 tới $C$), khi đó $j$ chính bằng $y_i$. Sau khi có ký hiệu này, ta có thể viết lại

$$J_i(\mathbf{W}) = -\log(a_{y_i,i}) \tag{15.6}$$

với $a_{y_i,i}$ là phần tử thứ $y_i$ của vector $\mathbf{a}_i$.

Kết hợp tất cả các cặp dữ liệu $\mathbf{x}_i, \mathbf{y}_i, i = 1, 2, \dots, N$, hàm mất mát cho softmax regression được xác định bởi

$$J(\mathbf{W}; \mathbf{X}, \mathbf{Y}) = -\frac{1}{N}\sum_{i=1}^N \log(a_{y_i,i}) \tag{15.7}$$

Ở đây, ma trận trọng số $\mathbf{W}$ là biến cần tối ưu. Mặc dù hàm mất mát này trông phức tạp, đạo hàm của nó rất gọn. Ta cũng có thể thêm weight decay để tránh overfitting bằng cách cộng thêm một đại lượng tỉ lệ với $\lVert\mathbf{W}\rVert_F^2$.

$$\bar{J}(\mathbf{W}; \mathbf{X}, \mathbf{Y}) = -\frac{1}{N}\left(\sum_{i=1}^N \log(a_{y_i,i}) + \frac{\lambda}{2}\lVert\mathbf{W}\rVert_F^2\right) \tag{15.8}$$

Trong các mục tiếp theo, chúng ta sẽ làm việc với hàm mất mát (15.7). Việc mở rộng cho hàm mất mát với regularization (15.8) không phức tạp vì đạo hàm của số hạng regularized $\frac{\lambda}{2}\lVert\mathbf{W}\rVert_F^2$ đơn giản là $\lambda\mathbf{W}$. Hàm mất mát (15.7) có thể được thực hiện trên Python như sau.[^2]

```python
def softmax_loss(X, y, W):
    """
    W: 2d numpy array of shape (d, C),
        each column correspoding to one output node
    X: 2d numpy array of shape (N, d), each row is one data point
    y: 1d numpy array -- label of each row of X
    """
    A = softmax_stable(X.dot(W))
    id0 = range(X.shape[0]) # indexes in axis 0, indexes in axis 1 are in y
    return -np.mean(np.log(A[id0, y]))
```

<CalloutBox type="note" title="Chú ý">

1. *Khi biểu diễn dưới dạng toán học, mỗi điểm dữ liệu là một cột của ma trận $\mathbf{X}$; nhưng khi làm việc với numpy, mỗi điểm dữ liệu được đọc theo `axis = 0` của mảng hai chiều `X`. Việc này thống nhất với các thư viện scikit-learn hay tensorflow ở chỗ `X[i]` được dùng để chỉ điểm dữ liệu thứ `i`, tính từ `0`. Tức là, nếu có $N$ điểm dữ liệu trong không gian $d$ chiều thì $\mathbf{X} \in \mathbb{R}^{d \times N}$, nhưng `X.shape == (N, d)`.*
2. *$\mathbf{W} \in \mathbb{R}^{d \times C}$, `W.shape == (d, c)`.*
3. *$\mathbf{W}^T\mathbf{X}$ sẽ được biểu diễn bởi `X.dot(W)`, và có `shape == (N, C)`.*
4. *Khi làm việc với phép nhân ma trận hay mảng nhiều chiều trong numpy, ta luôn nhớ chú ý tới kích thước của các ma trận sao cho các phép nhân thực hiện được.*

</CalloutBox>

### 15.3.3 Tối ưu hàm mất mát

Hàm mất mát sẽ được tối ưu bằng gradient descent, cụ thể là mini-batch gradient descent. Mỗi lần cập nhật của mini-batch gradient descent được thực hiện trên một *batch* có số phần tử $1 < k \ll N$. Để tính được đạo hàm của hàm mất mát theo tập con này, trước hết ta xem xét đạo hàm của hàm mất mát tại một điểm dữ liệu.

Với chỉ một cặp dữ liệu $(\mathbf{x}_i, \mathbf{y}_i)$, ta lại dùng (15.5)

$$\begin{aligned} J_i(\mathbf{W}) &= -\sum_{j=1}^C y_{ji}\log(a_{ji}) = -\sum_{j=1}^C y_{ji}\log\left(\frac{\exp(\mathbf{w}_j^T\mathbf{x}_i)}{\sum_{k=1}^C \exp(\mathbf{w}_k^T\mathbf{x}_i)}\right) \\ &= -\sum_{j=1}^C \left(y_{ji}\mathbf{w}_j^T\mathbf{x}_i - y_{ji}\log\left(\sum_{k=1}^C \exp(\mathbf{w}_k^T\mathbf{x}_i)\right)\right) \\ &= -\sum_{j=1}^C y_{ji}\mathbf{w}_j^T\mathbf{x}_i + \log\left(\sum_{k=1}^C \exp(\mathbf{w}_k^T\mathbf{x}_i)\right) \end{aligned} \tag{15.9}$$

Tiếp theo ta sử dụng công thức

$$\nabla_{\mathbf{W}}J_i(\mathbf{W}) = [\nabla_{\mathbf{w}_1}J_i(\mathbf{W}), \nabla_{\mathbf{w}_2}J_i(\mathbf{W}), \dots, \nabla_{\mathbf{w}_C}J_i(\mathbf{W})] \tag{15.10}$$

Trong đó, gradient theo từng cột của $\mathbf{w}_j$ có thể tính được dựa theo (15.9) và quy tắc chuỗi tính gradient

$$\begin{aligned} \nabla_{\mathbf{w}_j}J_i(\mathbf{W}) &= -y_{ji}\mathbf{x}_i + \frac{\exp(\mathbf{w}_j^T\mathbf{x}_i)}{\sum_{k=1}^C \exp(\mathbf{w}_k^T\mathbf{x}_i)}\mathbf{x}_i \\ &= -y_{ji}\mathbf{x}_i + a_{ji}\mathbf{x}_i = \mathbf{x}_i(a_{ji} - y_{ji}) \\ &= e_{ji}\mathbf{x}_i ~ (\text{v\'{\^o}}i~e_{ji} = a_{ji} - y_{ji}) \end{aligned} \tag{15.11}$$

Giá trị $e_{ji} = a_{ji} - y_{ji}$ chính là sự sai khác giữa đầu ra dự đoán và đầu ra thực sự tại thành phần thứ $j$. Kết hợp (15.10) và (15.11) với $\mathbf{e}_i = \mathbf{a}_i - \mathbf{y}_i$, ta có

$$\nabla_{\mathbf{W}}J_i(\mathbf{W}) = \mathbf{x}_i[e_{1i}, e_{2i}, \dots, e_{Ci}] = \mathbf{x}_i\mathbf{e}_i^T \tag{15.12}$$

$$\Rightarrow \nabla_{\mathbf{W}}J(\mathbf{W}) = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i\mathbf{e}_i^T = \frac{1}{N}\mathbf{X}\mathbf{E}^T \tag{15.13}$$

với $\mathbf{E} = \mathbf{A} - \mathbf{Y}$. Công thức tính đạo hàm đơn giản thế này giúp cho cả batch gradient descent, và mini-batch gradient descent đều có thể dễ dàng được áp dụng. Trong trường hợp mini-batch gradient, giả sử kích thước batch là $k$, ký hiệu $\mathbf{X}_b \in \mathbb{R}^{d \times k}, \mathbf{Y}_b \in \{0, 1\}^{C \times k}, \mathbf{A}_b \in \mathbb{R}^{C \times k}$ là dữ liệu ứng với một batch, công thức cập nhật cho một batch sẽ là

$$\mathbf{W} \gets \mathbf{W} - \frac{\eta}{N_b}\mathbf{X}_b\mathbf{E}_b^T \tag{15.14}$$

với $N_b$ là kích thước của mỗi batch. Hàm số tính đạo hàm theo $\mathbf{W}$ trong Python có thể được thực hiện như sau:

```python
def softmax_grad(X, y, W):
    """
    W: 2d numpy array of shape (d, C),
        each column correspoding to one output node
    X: 2d numpy array of shape (N, d), each row is one data point
    y: 1d numpy array -- label of each row of X
    """
    A = softmax_stable(X.dot(W)) # shape of (N, C)
    id0 = range(X.shape[0])
    A[id0, y] -= 1 # A - Y, shape of (N, C)
    return X.T.dot(A)/X.shape[0]
```

*Hàm này đã được kiểm chứng lại bằng hàm `check_grad`.*

Từ đó, ta có thể viết hàm số huấn luyện softmax regression như sau:

```python
def softmax_fit(X, y, W, lr = 0.01, nepoches = 100, tol = 1e-5, batch_size = 10):
    W_old = W.copy()
    ep = 0
    loss_hist = [loss(X, y, W)] # store history of loss
    N = X.shape[0]
    nbatches = int(np.ceil(float(N)/batch_size))
    while ep < nepoches:
        ep += 1
        mix_ids = np.random.permutation(N) # mix data
        for i in range(nbatches):
            # get the i-th batch
            batch_ids = mix_ids[batch_size*i:min(batch_size*(i+1), N)]
            X_batch, y_batch = X[batch_ids], y[batch_ids]
            W -= lr*softmax_grad(X_batch, y_batch, W) # update gradient descent
        loss_hist.append(softmax_loss(X, y, W))
        if np.linalg.norm(W - W_old)/W.size < tol:
            break
        W_old = W.copy()
    return W, loss_hist
```

Cuối cùng là hàm dự đoán nhãn của các điểm dữ liệu mới. Nhãn của một điểm dữ liệu mới được xác định bằng chỉ số của lớp dữ liệu có xác suất rơi vào cao nhất, và cũng chính là chỉ số của score cao nhất.

```python
def pred(W, X):
    """
    predict output of each columns of X . Class of each x_i is determined by
    location of max probability. Note that classes are indexed from 0.
    """
    return np.argmax(X.dot(W), axis =1)
```

## 15.4 Ví dụ trên Python {#vi-du-python}

Để minh hoạ ranh giới của các lớp dữ liệu khi sử dụng softmax regression, chúng ta cùng làm một ví dụ nhỏ trong không gian hai chiều với 5 lớp dữ liệu:

```python
C, N = 5, 500 # number of classes and number of points per class
means = [[2, 2], [8, 3], [3, 6], [14, 2], [12, 8]]
cov = [[1, 0], [0, 1]]
X0 = np.random.multivariate_normal(means[0], cov, N)
X1 = np.random.multivariate_normal(means[1], cov, N)
X2 = np.random.multivariate_normal(means[2], cov, N)
X3 = np.random.multivariate_normal(means[3], cov, N)
X4 = np.random.multivariate_normal(means[4], cov, N)
X = np.concatenate((X0, X1, X2, X3, X4), axis = 0) # each row is a datapoint
Xbar = np.concatenate((X, np.ones((X.shape[0], 1))), axis = 1) # bias trick

y = np.asarray([0]*N + [1]*N + [2]*N+ [3]*N + [4]*N)
W_init = np.random.randn(Xbar.shape[1], C)
W, loss_hist = softmax_fit(Xbar, y, W_init, batch_size = 10, nepoches = 100, lr =
    0.05)
```

<figure id="fig-15-5">
  <img src="/figures/ch15/fig-15-5.jpg" alt="Hình 15.5 Ví dụ sử dụng softmax regression cho năm lớp dữ liệu">
  <figcaption><strong>Hình 15.5:</strong> Ví dụ về sử dụng softmax regression cho năm lớp dữ liệu. (a) Nghiệm qua các epoches. (b) Kết quả phân lớp cuối cùng.</figcaption>
</figure>

Giá trị của hàm mất mát qua các vòng lặp được cho trên <FigRef figs="15.5">Hình 15.5a</FigRef>. Ta thấy rằng hàm mất mát giảm rất nhanh sau đó hội tụ. Các điểm dữ liệu huấn luyện của mỗi lớp là các điểm có màu khác nhau trong <FigRef figs="15.5">Hình 15.5b</FigRef>. Các phần có màu nền khác nhau là các *lãnh thổ* của mỗi lớp dữ liệu tìm được bằng softmax regression. Ta có thể thấy rằng các *đường ranh giới có dạng đường thẳng*. Kết quả phân chia lãnh thổ cũng khá tốt, chỉ có một số ít điểm trong tập huấn luyện bị phân lớp sai. Để ý thấy rằng dùng softmax regression tốt hơn rất nhiều so với phương pháp kết hợp các bộ phân lớp nhị phân.

**MNIST với softmax regression trong scikit-learn**

Trong scikit-learn, softmax regression được tích hợp trong class `sklearn.linear_model.LogisticRegression`. Như sẽ thấy trong phần thảo luận, logistic regression chính là softmax regression cho bài toán binary classification. Với bài toán multi-class classification, thư viện này mặc định sử dụng kỹ thuật one-vs-rest. Để sử dụng softmax regression, ta thay đổi thuộc tính `multi_class = 'multinomial'` và `solver = 'lbfgs'`. Ở đây, `'lbfgs'` là một phương pháp tối ưu rất mạnh cũng dựa trên đạo hàm. Trong khuôn khổ của cuốn sách, chúng ta sẽ không thảo luận về phương pháp này.

Quay lại với bài toán phân lớp chữ số viết tay trong cơ sở dữ liệu MNIST. Đoạn code dưới đây thực hiện việc lấy ra 10000 điểm dữ liệu trong số 70000 điểm làm tập kiểm thử, còn lại là tập huấn luyện. Bộ phân lớp được sử dụng là softmax regression.

```python
import numpy as np
from sklearn.datasets import fetch_mldata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
mnist = fetch_mldata('MNIST original', data_home='../../data/')

X = mnist.data
y = mnist.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=10000)

model = LogisticRegression(C = 1e5,
    solver = 'lbfgs', multi_class = 'multinomial') # C is inverse of lam
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy %.2f %%" % (100*accuracy_score(y_test, y_pred.tolist())))
```

Kết quả:

```text
Accuracy: 92.19 %
```

So với kết quả hơn 91.7% của one-vs-rest logistic regression, kết quả của softmax regression đã được cải thiện một chút. Kết quả thấp như thế này là có thể dự đoán được vì thực ra softmax regression vẫn chỉ tạo ra các đường ranh giới là các đường tuyến tính. Kết quả tốt nhất của bài toán phân loại chữ số trong MNIST hiện nay vào khoảng hơn 99.7%, đạt được bằng một convolutional neural network với rất nhiều hidden layer và layer cuối cùng chính là một softmax regression.

## 15.5 Thảo luận {#thao-luan}

### 15.5.1 Logistic regression là một trường hợp đặc biệt của softmax regression

Khi $C = 2$, softmax regression và logistic regression là giống nhau. Thật vậy, với $C = 2$, đầu ra của hàm softmax cho một đầu vào $\mathbf{x}$ là

$$a_1 = \frac{\exp(\mathbf{w}_1^T\mathbf{x})}{\exp(\mathbf{w}_1^T\mathbf{x}) + \exp(\mathbf{w}_2^T\mathbf{x})} = \frac{1}{1 + \exp((\mathbf{w}_2 - \mathbf{w}_1)^T\mathbf{x})}; \quad a_2 = 1 - a_1 \tag{15.15}$$

Từ đây ta thấy rằng, $a_1$ có dạng là một hàm sigmoid với vector hệ số $\mathbf{w} = -(\mathbf{w}_2 - \mathbf{w}_1)$. Khi $C = 2$, bạn đọc cũng có thể thấy rằng hàm mất mát của logistic regression và softmax regression là như nhau. Hơn nữa, mặc dù có hai outputs, softmax regression có thể biểu diễn bởi một output vì tổng của hai outputs luôn luôn bằng 1.

Softmax regression còn có các tên gọi khác là multinomial logistic regression, hay maximum entropy classifier. Giống như *logistic regression*, softmax *regression* được sử dụng trong các bài toán *classification*. Các tên gọi này được giữ lại vì vấn đề lịch sử.

### 15.5.2 Ranh giới tạo bởi softmax regression là một mặt tuyến tính

Thật vậy, dựa vào hàm softmax thì một điểm dữ liệu $\mathbf{x}$ được dự đoán là rơi vào class $j$ nếu $a_j \ge a_k, \forall k \ne j$. Bạn đọc có thể chứng minh được rằng

$$a_j \ge a_k \Leftrightarrow z_j \ge z_k \Leftrightarrow \mathbf{w}_j^T\mathbf{x} \ge \mathbf{w}_k^T\mathbf{x} \Leftrightarrow (\mathbf{w}_j - \mathbf{w}_k)^T\mathbf{x} \ge 0 \tag{15.16}$$

Như vậy, một điểm thuộc lớp thứ $j$ nếu và chỉ nếu $(\mathbf{w}_j - \mathbf{w}_k)^T\mathbf{x} \ge 0, \forall k \ne j$. Như vậy, *lãnh thổ* của mỗi lớp dữ liệu là giao của các *nửa không gian*. Nói cách khác, đường ranh giới giữa các lớp là các mặt tuyến tính.

### 15.5.3 Softmax Regression là một trong hai classifiers phổ biến nhất

Softmax regression cùng với multi-class support vector machine (Chương 29) là hai bộ phân lớp phổ biến nhất được dùng hiện nay. Softmax regression đặc biệt được sử dụng nhiều trong các deep neural network với rất nhiều hidden layer. Những layer phía trước có thể được coi như một bộ tạo vector đặc trưng, layer cuối cùng thường là một softmax regression.

### 15.5.4 Source code

Source code cho chương này có thể được tìm thấy tại <https://goo.gl/XU8ZXm>.

[^1]: Xem thêm về cách xử lý mảng numpy trong Python tại <https://fundaml.com>.
[^2]: Xem thêm: Truy cập vào nhiều phần tử của mảng hai chiều trong numpy - FundaML <https://goo.gl/SzLDxa>.
