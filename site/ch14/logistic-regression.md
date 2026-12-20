---
title: "Chương 14: Logistic regression"
description: "Chương 14: Logistic regression — hàm sigmoid, hàm mất mát và tối ưu, weight decay, triển khai Python, tính chất, ví dụ MNIST, bộ phân lớp nhị phân cho bài toán đa lớp."
---

# Chương 14: Logistic regression

## 14.1 Giới thiệu {#gioi-thieu}

### 14.1.1 Nhắc lại hai mô hình tuyến tính

Hai mô hình tuyến tính đã thảo luận trong cuốn sách này, linear regression và perceptron (PLA), đều có thể viết chung dưới dạng $y = f(\mathbf{w}^T\mathbf{x})$ với $f(s)$ là một hàm kích hoạt. Với $f(s) = s$ trong linear regression, và $f(s) = \sgn(s)$ trong PLA. Trong linear regression, tích vô hướng $\mathbf{w}^T\mathbf{x}$ được trực tiếp sử dụng để dự đoán output $y$, loại này phù hợp nếu ta cần dự đoán một đầu ra không bị chặn trên và dưới. Trong PLA, đầu ra chỉ nhận một trong hai giá trị 1 hoặc $-1$, phù hợp với các bài toán phân lớp nhị phân. Trong chương này, chúng ta sẽ thảo luận một mô hình tuyến tính với một hàm kích hoạt khác, thường được áp dụng cho các bài toán phân lớp nhị phân. Trong mô hình này, đầu ra có thể được thể hiện dưới dạng xác suất. Ví dụ, xác suất thi đỗ nếu biết thời gian ôn thi, xác suất ngày mai có mưa dựa trên những thông tin đo được trong ngày hôm nay, v.v.. Mô hình này có tên là *logistic regression*. Mặc dù trong tên có chứa từ *regression*, logistic regression thường được sử dụng nhiều hơn cho các bài toán phân lớp.

### 14.1.2 Một ví dụ nhỏ

<div id="bang-14-1">

**Bảng 14.1**: Thời gian ôn thi (Hours) và kết quả thi của 20 sinh viên.

<table>
<thead><tr><th>Hours</th><th>Pass</th><th>Hours</th><th>Pass</th><th>Hours</th><th>Pass</th><th>Hours</th><th>Pass</th></tr></thead>
<tbody>
<tr><td>0.5</td><td>0</td><td>0.75</td><td>0</td><td>1</td><td>0</td><td>1.25</td><td>0</td></tr>
<tr><td>1.5</td><td>0</td><td>1.75</td><td>0</td><td>1.75</td><td>1</td><td>2</td><td>0</td></tr>
<tr><td>2.25</td><td>1</td><td>2.5</td><td>0</td><td>2.75</td><td>1</td><td>4</td><td>0</td></tr>
<tr><td>3.25</td><td>1</td><td>3.5</td><td>0</td><td>4</td><td>1</td><td>4.25</td><td>1</td></tr>
<tr><td>4.5</td><td>1</td><td>4.75</td><td>1</td><td>5</td><td>1</td><td>5.5</td><td>1</td></tr>
</tbody>
</table>

</div>

Xét một ví dụ về sự liên quan giữa thời gian ôn thi và kết quả thi của 20 sinh viên được cho trong [Bảng 14.1](#bang-14-1). Bài toán đặt ra là từ dữ liệu này hãy xây dựng một mô hình đánh giá khả năng đỗ của một sinh viên dựa trên thời gian ôn thi. Dữ liệu trong [Bảng 14.1](#bang-14-1) được mô tả trên <FigRef figs="14.1">Hình 14.1</FigRef>. Nhìn chung, thời gian học càng nhiều thì khả năng đỗ càng cao. Tuy nhiên, không có một ngưỡng nào để có thể khẳng định rằng mọi sinh viên học nhiều thời gian hơn ngưỡng đó sẽ chắc chắn đỗ. Nói cách khác, dữ liệu của hai lớp này là không linearly separable, và vì vậy PLA sẽ không hữu ích ở đây. Tuy nhiên, thay vì dự đoán chính xác hai giá trị đỗ/trượt, ta có thể dự đoán xác suất để một sinh viên thi đỗ dựa trên thời gian ôn thi.

<figure id="fig-14-1">
  <img src="/figures/ch14/fig-14-1.jpg" alt="Hình 14.1 Ví dụ về kết quả thi dựa trên số giờ ôn tập">
  <figcaption><strong>Hình 14.1:</strong> Ví dụ về kết quả thi dựa trên số giờ ôn tập. Trục hoành thể hiện thời gian ôn tập của mỗi sinh viên, trục tung gồm hai giá trị 0/fail (các điểm màu đỏ) và 1/pass (các điểm màu xanh).</figcaption>
</figure>

### 14.1.3 Mô hình logistic regression

Quan sát <FigRef figs="14.2">Hình 14.2</FigRef> với các hàm kích hoạt $f(s)$ khác nhau.

<figure id="fig-14-2">
  <img src="/figures/ch14/fig-14-2.jpg" alt="Hình 14.2 Một vài ví dụ về các hàm kích hoạt khác nhau">
  <figcaption><strong>Hình 14.2:</strong> Một vài ví dụ về các hàm kích hoạt khác nhau.</figcaption>
</figure>

- Đường màu vàng biểu diễn một hàm kích hoạt tuyến tính. Đường này không bị chặn nên không phù hợp cho bài toán đang xét với đầu ra là một giá trị trong khoảng $[0, 1]$.
- Đường màu đỏ tương tự với hàm kích hoạt của PLA với ngưỡng có thể khác không.[^1]
- Các đường màu lam và lục phù hợp với bài toán đang xét hơn. Chúng có một vài tính chất quan trọng:
  - Là các hàm số liên tục nhận giá trị thực, bị chặn trong khoảng $(0, 1)$.
  - Nếu coi điểm có tung độ là $1/2$ là ngưỡng, các điểm càng xa ngưỡng về phía bên trái có giá trị càng gần 0, các điểm càng xa ngưỡng về phía bên phải có giá trị càng gần 1. Điều này *khớp* với nhận xét rằng học càng nhiều thì xác suất đỗ càng cao và ngược lại.
  - Hai hàm này có đạo hàm mọi nơi, vì vậy có thể được lợi trong việc tối ưu.

**Hàm sigmoid và tanh**

Trong số các hàm số có ba tính chất nói trên, hàm *sigmoid*:

$$f(s) = \frac{1}{1 + e^{-s}} \triangleq \sigma(s) \tag{14.1}$$

được sử dụng nhiều nhất, vì nó bị chặn trong khoảng $(0, 1)$. Thêm nữa,

$$\lim_{s \to -\infty} \sigma(s) = 0; \quad \lim_{s \to +\infty} \sigma(s) = 1 \tag{14.2}$$

Thú vị hơn,

$$\sigma'(s) = \frac{e^{-s}}{(1 + e^{-s})^2} = \frac{1}{1 + e^{-s}}\frac{e^{-s}}{1 + e^{-s}} = \sigma(s)(1 - \sigma(s)) \tag{14.3}$$

Với đạo hàm đơn giản, hàm sigmoid được sử dụng rộng rãi trong neural network. *Các bạn sẽ sớm thấy hàm sigmoid được khám phá ra như thế nào.*

Ngoài ra, hàm *tanh* cũng hay được sử dụng: $\tanh(s) = \frac{e^s - e^{-s}}{e^s + e^{-s}}$. Hàm số này nhận giá trị trong khoảng $(-1, 1)$. Bạn đọc có thể chứng minh được rằng $\tanh(s) = 2\sigma(2s) - 1$.

Hàm sigmoid có thể được thực hiện trên Python như sau.

```python
def sigmoid(S):
    """
    S: an numpy array
    return sigmoid function of each element of S
    """
    return 1/(1 + np.exp(-S))
```

## 14.2 Hàm mất mát và phương pháp tối ưu {#ham-mat-mat}

### 14.2.1 Xây dựng hàm mất mát

Với các mô hình với hàm kích hoạt màu lam và lục như trên, ta có thể giả sử rằng xác suất để một điểm dữ liệu $\mathbf{x}$ rơi vào lớp thứ nhất là $f(\mathbf{w}^T\mathbf{x})$ và rơi vào lớp còn lại là $1 - f(\mathbf{w}^T\mathbf{x})$:

$$p(y_i = 1 \mid \mathbf{x}_i; \mathbf{w}) = f(\mathbf{w}^T\mathbf{x}_i) \tag{14.4}$$

$$p(y_i = 0 \mid \mathbf{x}_i; \mathbf{w}) = 1 - f(\mathbf{w}^T\mathbf{x}_i) \tag{14.5}$$

trong đó $p(y_i = 1 \mid \mathbf{x}_i; \mathbf{w})$ được hiểu là xác suất xảy ra sự kiện đầu ra $y_i = 1$ khi biết tham số mô hình $\mathbf{w}$ và dữ liệu đầu vào $\mathbf{x}_i$. Mục đích cuối cùng là tìm các hệ số $\mathbf{w}$ sao cho với các điểm dữ liệu ứng với $y_i = 1$, $f(\mathbf{w}^T\mathbf{x}_i)$ gần với 1, và ngược lại. Ký hiệu $z_i = f(\mathbf{w}^T\mathbf{x}_i)$, hai biểu thức (14.4) và (14.5) có thể được viết chung dưới dạng

$$p(y_i \mid \mathbf{x}_i; \mathbf{w}) = z_i^{y_i}(1 - z_i)^{1-y_i} \tag{14.6}$$

Biểu thức này tương đương với hai biểu thức (14.4) và (14.5) ở trên vì khi $y_i = 1$, phần thứ hai của vế phải sẽ bằng 1, khi $y_i = 0$, phần thứ nhất sẽ bằng 1. Chúng ta muốn mô hình gần với dữ liệu đã cho nhất, tức xác suất này đạt giá trị cao nhất.

Xét toàn bộ tập dữ liệu với ma trận dữ liệu $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_N] \in \mathbb{R}^{d \times N}$ và vector đầu ra tương ứng với mỗi cột $\mathbf{y} = [y_1, y_2, \dots, y_N]$. Ta cần giải bài toán tối ưu

$$\mathbf{w} = \operatorname*{arg max}_{\mathbf{w}} p(\mathbf{y} \mid \mathbf{X}; \mathbf{w}) \tag{14.7}$$

Đây chính là một bài toán maximum likelihood estimation với tham số mô hình $\mathbf{w}$ cần được ước lượng. Giả sử rằng các điểm dữ liệu được sinh ra một cách ngẫu nhiên độc lập với nhau, ta có thể viết

$$p(\mathbf{y} \mid \mathbf{X}; \mathbf{w}) = \prod_{i=1}^N p(y_i \mid \mathbf{x}_i; \mathbf{w}) = \prod_{i=1}^N z_i^{y_i}(1 - z_i)^{1-y_i} \tag{14.8}$$

Lấy logarit tự nhiên, đổi dấu, và lấy trung bình, ta thu được hàm số

$$J(\mathbf{w}) = -\frac{1}{N}\log p(\mathbf{y} \mid \mathbf{X}; \mathbf{w}) = -\frac{1}{N}\sum_{i=1}^N (y_i\log z_i + (1 - y_i)\log(1 - z_i)) \tag{14.9}$$

với chú ý rằng $z_i$ là một hàm số của $\mathbf{w}$ và $\mathbf{x}_i$. Hàm số này chính là hàm mất mát của logistic regression. Ta cần đi tìm $\mathbf{w}$ để $J(\mathbf{w})$ đạt giá trị nhỏ nhất (vì ta đã đổi dấu của biểu thức trong dấu argmax của (14.7)).

### 14.2.2 Tối ưu hàm mất mát

Bài toán tối ưu hàm mất mát của logistic regression có thể được giải quyết bằng stochastic gradient descent (SGD). Tại mỗi vòng lặp, $\mathbf{w}$ sẽ được cập nhật dựa trên một điểm dữ liệu ngẫu nhiên. Hàm mất mát của logistic regression với chỉ một điểm dữ liệu $(\mathbf{x}_i, y_i)$ và đạo hàm của nó lần lượt là

$$J(\mathbf{w}; \mathbf{x}_i, y_i) = -(y_i\log z_i + (1 - y_i)\log(1 - z_i)) \tag{14.10}$$

$$\nabla_{\mathbf{w}}J(\mathbf{w}; \mathbf{x}_i, y_i) = -\left(\frac{y_i}{z_i} - \frac{1 - y_i}{1 - z_i}\right)(\nabla_{\mathbf{w}}z_i) = \frac{z_i - y_i}{z_i(1 - z_i)}(\nabla_{\mathbf{w}}z_i) \tag{14.11}$$

ở đây ta đã sử dụng quy tắc chuỗi để tính đạo hàm với $z_i = f(\mathbf{w}^T\mathbf{x})$. Để cho biểu thức này trở nên *gọn* và *đẹp* hơn, ta sẽ tìm hàm $z = f(\mathbf{w}^T\mathbf{x})$ sao cho mẫu số bị triệt tiêu.

Nếu đặt $s = \mathbf{w}^T\mathbf{x}$, ta sẽ có

$$\nabla_{\mathbf{w}}z_i = \frac{\partial z_i}{\partial s}(\nabla_{\mathbf{w}}s) = \frac{\partial z_i}{\partial s}\mathbf{x} \tag{14.12}$$

Một cách tự nhiên, ta sẽ tìm hàm số $z = f(s)$ sao cho:

$$\frac{\partial z}{\partial s} = z(1 - z) \tag{14.13}$$

để triệt tiêu mẫu số trong biểu thức (14.11). Phương trình vi phân này không quá phức tạp. Thật vậy, (14.13) tương đương với

<div class="math-chain">

$$\frac{\partial z}{z(1 - z)} = \partial s$$

$$\Leftrightarrow \left(\frac{1}{z} + \frac{1}{1 - z}\right)\partial z = \partial s$$

$$\Leftrightarrow \log z - \log(1 - z) = s + C$$

$$\Leftrightarrow \log\frac{z}{1 - z} = s + C$$

$$\Leftrightarrow \frac{z}{1 - z} = e^{s+C}$$

$$\Leftrightarrow z = e^{s+C}(1 - z)$$

$$\Leftrightarrow z = \frac{e^{s+C}}{1 + e^{s+C}} = \frac{1}{1 + e^{-s-C}} = \sigma(s + C)$$

</div>

với $C$ là một hằng số. Đơn giản chọn $C = 0$, ta được $z = f(\mathbf{w}^T\mathbf{x}) = \sigma(s)$. Đây chính là lý do hàm sigmoid được ra đời. Logistic regression với hàm kích hoạt là hàm sigmoid được sử dụng phổ biến nhất. Mô hình này còn có tên là *logistic sigmoid regression*. Khi nói logistic regression, ta ngầm hiểu rằng đó chính là logistic sigmoid regression.

Thay (14.12) và (14.13) vào (14.11) ta thu được

$$\nabla_{\mathbf{w}}J(\mathbf{w}; \mathbf{x}_i, y_i) = (z_i - y_i)\mathbf{x}_i = (\sigma(\mathbf{w}^T\mathbf{x}_i) - y_i)\mathbf{x}_i \tag{14.14}$$

Và công thức cập nhật nghiệm cho logistic sigmoid regression sử dụng SGD là

$$\mathbf{w} \gets \mathbf{w} - \eta(z_i - y_i)\mathbf{x}_i = \mathbf{w} - \eta(\sigma(\mathbf{w}^T\mathbf{x}_i) - y_i)\mathbf{x}_i \tag{14.15}$$

với $\eta$ là một learning rate dương.

### 14.2.3 Logistic regression với weight decay

Một trong các kỹ thuật phổ biến giúp tránh overfitting với các neural network là sử dụng *weight decay*. Weight decay là một kỹ thuật *regularization*, trong đó một đại lượng *tỉ lệ* với bình phương norm 2 của vector hệ số được cộng vào hàm mất mát để hạn chế độ lớn của các hệ số. Hàm mất mát trở thành

$$\bar{J}(\mathbf{w}) = \frac{1}{N}\sum_{i=1}^N \left(-y_i\log z_i - (1 - y_i)\log(1 - z_i) + \frac{\lambda}{2}\lVert\mathbf{w}\rVert_2^2\right) \tag{14.16}$$

Công thức cập nhật SGD cho $\mathbf{w}$ với hàm này cũng đơn giản vì phần regularization có đạo hàm đơn giản:

$$\mathbf{w} \gets \mathbf{w} - \eta\left((\sigma(\mathbf{w}^T\mathbf{x}_i) - y_i)\mathbf{x}_i + \lambda\mathbf{w}\right) \tag{14.17}$$

## 14.3 Triển khai thuật toán trên Python {#trien-khai-python}

Hàm ước lượng xác suất cho mỗi điểm dữ liệu và hàm tính giá trị hàm mất mát với weight decay có thể được thực hiện như sau trong Python.

```python
def prob(w, X):
    """
    X: a 2d numpy array of shape (N, d). N datatpoint, each with size d
    w: a 1d numpy array of shape (d)
    """
    return sigmoid(X.dot(w))
def loss(w, X, y, lam):
    """
    X, w as in prob
    y: a 1d numpy array of shape (N). Each elem = 0 or 1
    """
    z = prob(w, X)
    return -np.mean(y*np.log(z) + (1-y)*np.log(1-z)) + 0.5*lam/X.shape[0]*np.sum(w*w)
```

Từ công thức (14.17), ta có thể thực hiện thuật toán tìm $\mathbf{w}$ cho logistic regression như sau.

```python
def logistic_regression(w_init, X, y, lam = 0.001, lr = 0.1, nepoches = 2000):
    # lam - reg paramether, lr - learning rate, nepoches - number of epoches
    N, d = X.shape[0], X.shape[1]
    w = w_old = w_init
    loss_hist = [loss(w_init, X, y, lam)] # store history of loss in loss_hist
    ep = 0
    while ep < nepoches:
        ep += 1
        mix_ids = np.random.permutation(N)
        for i in mix_ids:
            xi = X[i]
            yi = y[i]
            zi = sigmoid(xi.dot(w))
            w = w - lr*((zi - yi)*xi + lam*w)
        loss_hist.append(loss(w, X, y, lam))
        if np.linalg.norm(w - w_old)/d < 1e-6:
            break
        w_old = w
    return w, loss_hist
```

### 14.3.1 Logistic regression cho ví dụ ban đầu

Áp dụng vào bài toán ví dụ ban đầu.

```python
X = np.array([[0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50,
          2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75, 5.00, 5.50]]).T
y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])

# bias trick
Xbar = np.concatenate((X, np.ones((N, 1))), axis = 1)
w_init = np.random.randn(Xbar.shape[1])
lam = 0.0001
w, loss_hist = logistic_regression(w_init, Xbar, y, lam, lr = 0.05, nepoches = 500)
print(w)
print(loss(w, Xbar, y, lam))
```

<figure id="fig-14-3">
  <img src="/figures/ch14/fig-14-3.jpg" alt="Hình 14.3 Nghiệm của logistic regression cho bài toán dự đoán kết quả thi">
  <figcaption><strong>Hình 14.3:</strong> Nghiệm của logistic regression cho bài toán dự đoán kết quả thi dựa trên thời gian học. (a) Đường màu lục thể hiện xác suất thi đỗ dựa trên thời gian học. Điểm tam giác vàng thể hiện ngưỡng ra quyết định đỗ/trượt. Điểm này có thể thay đổi tuỳ vào bài toán. (b) Giá trị của hàm mất mát qua các vòng lặp. Hàm mất mát giảm rất nhanh và hội tụ rất sớm.</figcaption>
</figure>

*Kết quả:*

```text
Solution of Logistic Regression: [ 1.54337021 -4.06486702]
Final loss: 0.402446724975
```

Từ đây ta có thể rút ra xác suất thi đỗ dựa trên công thức:

<p class="pseudo-eq"><code>probability_of_pass ≈ sigmoid(1.54 * hours_of_studying - 4.06)</code></p>

Biểu thức này cũng chỉ ra rằng xác suất thi đỗ tăng khi thời gian ôn tập tăng, do sigmoid là một hàm *đồng biến*. Nghiệm của mô hình logistic regression và giá trị hàm mất mát qua mỗi epoch được mô tả trên <FigRef figs="14.3">Hình 14.3</FigRef>.

### 14.3.2 Ví dụ với dữ liệu hai chiều

Chúng ta xét thêm một ví dụ nhỏ trong không gian hai chiều. Giả sử có hai lớp xanh và đỏ với dữ liệu được phân bố như <FigRef figs="14.4">Hình 14.4a</FigRef>. Với dữ liệu đầu vào nằm trong không gian hai chiều, hàm sigmoid có dạng như thác nước như <FigRef figs="14.4">Hình 14.4b</FigRef>.

Kết quả tìm được khi áp dụng mô hình logistic regression được minh họa như <FigRef figs="14.5">Hình 14.5</FigRef> với màu nền thể hiện xác suất điểm đó thuộc class đỏ. Màu xanh đậm thể hiện giá trị 0, màu đỏ đậm thể hiện giá trị rất gần với 1.

Khi phải lựa chọn một ranh giới thay vì xác suất, ta quan sát thấy các đường thẳng nằm trong khu vực lục và vàng là một lựa chọn hợp lý. Ta sẽ chứng minh ở phần sau rằng tập hợp các điểm cho cùng xác suất đầu ra tạo thành một siêu phẳng.

Source code cho chương này có thể được tìm thấy tại <https://goo.gl/9e7sPF>.

<figure id="fig-14-4">
  <img src="/figures/ch14/fig-14-4.jpg" alt="Hình 14.4 Dữ liệu hai chiều và hàm sigmoid trong không gian đó">
  <figcaption><strong>Hình 14.4:</strong> Ví dụ về dữ liệu trong không gian hai chiều và hàm sigmoid trong không gian đó.</figcaption>
</figure>

<figure id="fig-14-5">
  <img src="/figures/ch14/fig-14-5.jpg" alt="Hình 14.5 Logistic Regression với dữ liệu hai chiều">
  <figcaption><strong>Hình 14.5:</strong> Ví dụ về Logistic Regression với dữ liệu hai chiều. Vùng màu đỏ càng đậm thể hiện xác suất thuộc lớp dữ liệu đỏ càng cao, vùng màu xanh càng đậm thể hiện xác suất thuộc lớp dữ liệu đỏ càng thấp - tức xác suất thuộc lớp dữ liệu xanh càng cao. Vùng biên giữa hai lớp thể hiện các điểm thuộc vào mỗi lớp với xác suất thấp hơn (độ tin cậy thấp hơn).</figcaption>
</figure>

Cách sử dụng logistic regression trong thư viện scikit-learn có thể được tìm thấy tại <https://goo.gl/BJLJNx>.

## 14.4 Tính chất của logistic regression {#tinh-chat}

1. **Logistic Regression được sử dụng nhiều trong các bài toán Classification.**

Mặc dù trong tên có từ *regression*, logistic regression được sử dụng nhiều trong các bài toán classification. Sau khi tìm được mô hình, việc xác định class $y$ cho một điểm dữ liệu $\mathbf{x}$ được xác định bằng việc so sánh hai biểu thức xác suất

$$P(y = 1 \mid \mathbf{x}; \mathbf{w}); \quad P(y = 0 \mid \mathbf{x}; \mathbf{w}) \tag{14.18}$$

Nếu biểu thức thứ nhất lớn hơn, ta kết luận điểm dữ liệu thuộc class 1, và ngược lại. Vì tổng hai biểu thức này luôn bằng một nên một cách gọn hơn, ta chỉ cần xác định xem $P(y = 1 \mid \mathbf{x}; \mathbf{w})$ lớn hơn 0.5 hay không.

2. **Đường ranh giới tạo bởi logistic regression là một siêu phẳng**

Thật vậy, giả sử những điểm có xác suất đầu ra lớn hơn 0.5 được coi là thuộc vào lớp có nhãn là 1. Tập hợp các điểm này là nghiệm của bất phương trình

$$P(y = 1 \mid \mathbf{x}; \mathbf{w}) > 0.5 \Leftrightarrow \frac{1}{1 + e^{-\mathbf{w}^T\mathbf{x}}} > 0.5 \Leftrightarrow e^{-\mathbf{w}^T\mathbf{x}} < 1 \Leftrightarrow \mathbf{w}^T\mathbf{x} > 0 \tag{14.19}$$

Nói cách khác, tập hợp các điểm thuộc lớp 1 tạo thành *nửa không gian* (*halfspace*) $\mathbf{w}^T\mathbf{x} > 0$, tập hợp các điểm thuộc lớp 0 tạo thành nửa không gian còn lại. Ranh giới giữa hai lớp chính là siêu phẳng $\mathbf{w}^T\mathbf{x} = 0$.

Chính vì điều này, logistic regression được coi như một bộ phân lớp tuyến tính.

3. **Logistic regression không yêu cầu giả thiết linearly separable.**

Một điểm cộng của logistic regression so với PLA là nó không cần có giả thiết dữ liệu hai lớp là linearly separable. Tuy nhiên, ranh giới tìm được vẫn có dạng tuyến tính. Vì vậy, mô hình này chỉ phù hợp với loại dữ liệu mà hai lớp gần với linearly separable, tức chỉ có một vài điểm dữ liệu phá vỡ tính linearly separable của hai lớp.

4. **Ngưỡng ra quyết định có thể thay đổi.**

Hàm dự đoán đầu ra của các điểm dữ liệu mới có thể được viết như sau.

```python
def predict(w, X, threshold = 0.5):
    """
    predict output of each row of X
    X: a numpy array of shape (N, d)
    threshold: a threshold between 0 and 1
    return a 1d numpy array, each element is 0 or 1
    """
    res = np.zeros(X.shape[0])
    res[np.where(prob(w, X) > threshold)[0]] = 1
    return res
```

Trong các ví dụ đã nêu, ngưỡng ra quyết định đều được lấy tại 0.5. Trong nhiều trường hợp, ngưỡng này có thể được thay đổi. Ví dụ, việc xác định các giao dịch là lừa đảo của một công ty tín dụng là rất quan trọng. Việc phân lớp nhầm một giao dịch lừa đảo thành một giao dịch thông thường gây ra hậu quả nghiêm trọng hơn chiều ngược lại. Trong bài toán đó, ngưỡng phân loại có thể giảm xuống còn 0.3. Nghĩa là các giao dịch được dự đoán là lừa đảo với xác suất lớn hơn 0.3 sẽ được xếp vào lớp lừa đảo và nên được tiếp tục đánh giá bằng các bước khác.

5. Khi biểu diễn theo neural networks, linear regression, PLA, và logistic regression có thể được biểu diễn như trên <FigRef figs="14.6">Hình 14.6</FigRef>. Sự khác nhau chỉ nằm ở lựa chọn hàm kích hoạt.

<figure id="fig-14-6">
  <img src="/figures/ch14/fig-14-6.jpg" alt="Hình 14.6 Biểu diễn linear regression, PLA và logistic regression dạng neural network">
  <figcaption><strong>Hình 14.6:</strong> Biểu diễn linear regression, PLA, và logistic regression dưới dạng neural network.</figcaption>
</figure>

## 14.5 Bài toán phân biệt hai chữ số viết tay {#phan-biet-chu-so}

Chúng ta cùng làm một ví dụ thực tế hơn với bài toán phân biệt hai chữ số 0 và 1 trong bộ cơ sở dữ liệu MNIST. Trong mục này, chúng ta sẽ sử dụng class `LogisticRegression` trong thư viện scikit-learn. Trước tiên, ta khai báo các thư viện và tải về bộ cơ sở dữ liệu MNIST.

```python
import numpy as np
from sklearn.datasets import fetch_mldata
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
mnist = fetch_mldata('MNIST original', data_home='../../data/')
N, d = mnist.data.shape
```

Có tổng cộng 70000 điểm dữ liệu trong tập dữ liệu MNIST, mỗi điểm là một mảng 784 phần tử tương ứng với 784 pixel. Mỗi chữ số từ 0 đến 9 chiếm khoảng 10%. Chúng ta sẽ lấy ra tất cả các điểm ứng với chữ số 0 và 1, sau đó lấy ra ngẫu nhiên 2000 điểm làm test set, phần còn lại đóng vai trò training set.

```python
X_all = mnist.data
y_all = mnist.target

X0 = X_all[np.where(y_all == 0)[0]] # all digit 0
X1 = X_all[np.where(y_all == 1)[0]] # all digit 1
y0 = np.zeros(X0.shape[0]) # class 0 label
y1 = np.ones(X1.shape[0]) # class 1 label

X = np.concatenate((X0, X1), axis = 0) # all digits
y = np.concatenate((y0, y1)) # all labels

# split train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=2000)
```

<figure id="fig-14-7">
  <img src="/figures/ch14/fig-14-7.jpg" alt="Hình 14.7 Các chữ số bị phân lớp lỗi với hai chữ số 0 và 1">
  <figcaption><strong>Hình 14.7:</strong> Các chữ số bị phân lớp lỗi trong bài toán phân lớp nhị phân với hai chữ số 0 và 1.</figcaption>
</figure>

Tiếp theo, ta xây dựng mô hình logistic regression trên training set và dự đoán nhãn của các điểm trong test set. Kết quả này được so sánh với nhãn thật của mỗi điểm dữ liệu để tính độ chính xác của bộ phân lớp trên tập kiểm thử.

```python
model = LogisticRegression(C = 1e5) # C is inverse of lam
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy %.2f %%" % (100*accuracy_score(y_test, y_pred.tolist())))
```

Tuyệt vời, gần như 100% được phân loại chính xác. Điều này là dễ hiểu vì hai chữ số 0 và 1 khác nhau rất nhiều.

Tiếp theo, ta cùng đi tìm những ảnh bị phân loại sai và hiển thị chúng.

```python
mis = np.where((y_pred - y_test) !=0)[0]
Xmis = X_test[mis, :]

from display_network import *
filename = 'mnist_mis.pdf'
with PdfPages(filename) as pdf:
    plt.axis('off')
    A = display_network(Xmis.T, 1, Xmis.shape[0])
    f2 = plt.imshow(A, interpolation='nearest' )
    plt.gray()
    pdf.savefig(bbox_inches='tight')
    plt.show()
```

Chỉ có hai chữ số bị phân lớp lỗi được cho trên <FigRef figs="14.7">Hình 14.7</FigRef>. Trong đó, chữ số 0 bị phân lớp lỗi là dễ hiểu vì nó trông rất giống chữ số 1.

Bạn đọc có thể xem thêm ví dụ về bài toán xác định giới tính dựa trên ảnh khuôn mặt tại <https://goo.gl/9V8wdD>.

## 14.6 Bộ phân lớp nhị phân cho bài toán phân lớp đa lớp {#bo-phan-lop-nhi-phan}

Logistic regression được áp dụng cho các bài toán phân lớp nhị phân. Các bài toán phân lớp thực tế có thể có nhiều hơn hai lớp dữ liệu rất nhiều, được gọi là bài toán *phân lớp đa lớp* (*multi-class classification*). Với một vài kỹ thuật nhỏ, ta có thể áp dụng logistic regression cho các bài toán phân lớp đa lớp.

Có *ít nhất* bốn cách để áp dụng logistic regression hay các bộ phân lớp nhị phân vào các bài toán phân lớp đa lớp.

### 14.6.1 One-vs-one

Xây dựng rất nhiều các bộ phân lớp nhị phân cho từng cặp hai lớp dữ liệu. Bộ thứ nhất phân biệt lớp thứ nhất và thứ hai, bộ thứ hai phân biệt lớp thứ nhất và lớp thứ ba, v.v.. Dữ liệu mới được đưa vào tất cả các bộ phân lớp nhị phân nêu trên. Kết quả cuối cùng có thể được xác định bằng cách xem lớp nào mà điểm dữ liệu đó được phân vào nhiều nhất. Hoặc với logistic regression thì ta có thể tính *tổng các xác suất* mà điểm dữ liệu đó rơi vào mỗi lớp. Như vậy, nếu có $C$ lớp thì số bộ phân lớp cần dùng là $\frac{C(C-1)}{2}$. Đây là một con số lớn, cách làm này không lợi về tính toán. Hơn nữa, nếu một chữ số thực ra là chữ số `1`, nhưng lại được đưa vào bộ phân lớp giữa các chữ số `5` và `6`, thì cả hai khả năng đều không hợp lý.

### 14.6.2 Phân tầng

Cách làm như **one-vs-one** sẽ mất rất nhiều thời gian huấn luyện vì có quá nhiều bộ phân lớp cần được xây dựng. Một cách giúp giảm số bộ phân lớp nhị phân là *phân tầng* (*hierarchical*). Ý tưởng của phương pháp này có thể được thấy qua ví dụ sau.

Giả sử ta có bài toán phân lớp 4 chữ số 4, 5, 6, 7 trong MNIST. Vì chữ số 4 và 7 khá giống nhau, chữ số 5 và 6 khá giống nhau nên trước tiên ta xây dựng bộ phân lớp [4, 7] *vs* [5, 6]. Sau đó xây dựng thêm hai bộ 4 *vs* 7 và 5 *vs* 6. Tổng cộng, ta cần ba bộ phân lớp. Chú ý rằng có nhiều cách chia khác nhau, ví dụ [4, 5, 6] *vs* 7, [4, 5] *vs* 6, rồi 4 *vs* 5. Ưu điểm của kỹ thuật này là nó sử dụng ít bộ phân lớp tuyến tính hơn *one-vs-one*. Hạn chế lớn nhất của nó là việc nếu chỉ một bộ phân lớp cho kết quả sai thì kết quả cuối cùng chắc chắn sẽ sai. Ví dụ, nếu một ảnh chứa chữ số 5 bị phân lớp lỗi bởi bộ phân lớp đầu tiên, nó sẽ bị phân sang nhánh [4, 7]. Cuối cùng, nó sẽ bị phân vào lớp 4 hoặc 7, cả hai đều không chính xác.

### 14.6.3 Binary coding

Có một cách giảm số binary classifiers hơn nữa là *binary coding*, tức *mã hóa* output của mỗi lớp bằng một số nhị phân. Ví dụ, nếu có bốn lớp dữ liệu thì các lớp được mã hoá là 00, 01, 10, và 11. Với cách làm này, số bộ phân lớp nhị phân cần xây dựng chỉ là $m = \lceil\log_2(C)\rceil$ trong đó $C$ là số lớp, $\lceil a\rceil$ là *số nguyên nhỏ nhất không nhỏ hơn* $a$. Bộ thứ nhất đi tìm bit đầu tiên của output (đã được mã hóa nhị phân), bộ thứ hai sẽ đi tìm bit thứ hai, v.v.. Cách làm này sử dụng một số lượng nhỏ nhất các bộ phân lớp tuyến tính. Tuy nhiên, nó có một hạn chế rất lớn là chỉ cần một bit bị phân loại sai sẽ dẫn đến dữ liệu bị phân loại sai. Hơn nữa, nếu số lớp không phải là lũy thừa của hai, mã nhị phân nhận được có thể là một giá trị không tương ứng với lớp nào.

<figure id="fig-14-8">
  <img src="/figures/ch14/fig-14-8.jpg" alt="Hình 14.8 Phân phối của các lớp dữ liệu trong bài toán phân lớp đa lớp">
  <figcaption><strong>Hình 14.8:</strong> Một số ví dụ về phân phối của các lớp dữ liệu trong bài toán phân lớp đa lớp.</figcaption>
</figure>

### 14.6.4 one-vs-rest hay one-hot coding

Kỹ thuật được sử dụng nhiều nhất là **one-vs-rest** (một số tài liệu gọi là **one-vs-all**, **one-against-rest**, hoặc **one-against-all**). Cụ thể, nếu có $C$ lớp thì ta sẽ xây dựng $C$ bộ phân lớp nhị phân, mỗi bộ tương ứng với một lớp. Bộ thứ nhất giúp phân biệt lớp thứ nhất với các lớp còn lại, tức xem một điểm có thuộc lớp thứ nhất hay không, hoặc xác suất để một điểm rơi vào lớp đó là bao nhiêu. Tương tự như thế, bộ thứ hai sẽ phân biệt lớp thứ hai với các lớp còn lại, v.v.. Kết quả cuối cùng có thể được xác định bằng cách xác định lớp mà một điểm rơi vào với xác suất cao nhất.

Logistic regression trong thư viện sklearn có thể được dùng trực tiếp để áp dụng vào các bài toán phân lớp đa lớp với kỹ thuật **one-vs-rest**. Với bài toán MNIST, để dùng logistic regression kết hợp với one-vs-rest (mặc định trong scikit-learn), ta có thể làm như sau.

```python
# all class
X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=10000)
model = LogisticRegression(C = 1e5) # C is inverse of lam
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy %.2f %%" % (100*accuracy_score(y_test, y_pred.tolist())))
```

Kết quả thu được khoảng 91.7%. Đây vẫn là một kết quả quá thấp so với con số 99.7% mà deep learning đã đạt được. Ngay cả K-nearest neighbors cũng đã đạt khoảng 96 %.

## 14.7 Thảo luận {#thao-luan}

### 14.7.1 Kết hợp các phương pháp trên

Trong nhiều trường hợp, ta cần phải kết hợp hai hoặc ba trong số bốn kỹ thuật đã đề cập. Xét ba ví dụ trong <FigRef figs="14.8">Hình 14.8</FigRef>.

- <FigRef figs="14.8">Hình 14.8a</FigRef>: cả 4 phương pháp trên đây đều có thể áp dụng được.
- <FigRef figs="14.8">Hình 14.8b</FigRef>: one-vs-rest không phù hợp vì lớp màu lục và hợp của lớp lam và lớp đỏ là không (gần) *linearly separable*. Lúc này, one-vs-one hoặc hierarchical phù hợp hơn.
- <FigRef figs="14.8">Hình 14.8c</FigRef>: Tương tự như trên, ba lớp lam, lục, đỏ *thẳng hàng* nên sẽ không dùng được one-vs-rest. Trong khi đó, one-vs-one vẫn hiệu quả vì từng cặp lớp dữ liệu là *linearly separable*. Tương tự hierarchical cũng làm việc nếu ta phân chia các nhóm một cách hợp lý. Hoặc chúng ta có thể kết hợp nhiều phương pháp. Ví dụ: dùng one-vs-rest để tìm *đỏ* với *không đỏ*. Nếu một điểm dữ liệu là *không đỏ*, với ba lớp còn lại, ta lại quay lại trường hợp Hình 14.8a và có thể dùng các phương pháp khác. Nhưng khó khăn vẫn nằm ở việc phân nhóm như thế nào, liệu rằng những lớp nào có thể cho vào cùng một nhóm?

Với bài toán phân lớp đa lớp, nhìn chung các kỹ thuật sử dụng các bộ phân lớp nhị phân đã trở nên ít hiệu quả hơn so với các phương pháp mới. Mời bạn đọc thêm Chương 15 và Chương 29 để tìm hiểu về các bộ phân lớp đa lớp phổ biến nhất hiện nay.

### 14.7.2 Biểu diễn các kỹ thuật đã nêu dưới dạng neural network

Lấy ví dụ với bài toán có bốn lớp dữ liệu 1, 2, 3, 4; ta có thể biểu diễn các mô hình được đề cập trong Mục 14.6 dưới dạng neural network như trên <FigRef figs="14.9">Hình 14.9</FigRef>. Các node màu đỏ thể hiện đầu ra là một trong hai giá trị.

Các network này đều có nhiều node ở output layer, và một vector trọng số $\mathbf{w}$ bây giờ đã trở thành *ma trận trọng số* $\mathbf{W}$ mà mỗi cột của nó tương ứng với vector trọng số của một node output. Việc tối ưu đồng thời các bộ phân lớp nhị phân trong mỗi network cũng được tổng quát lên nhờ các phép tính với ma trận. Lúc này, công thức cập nhật của logistic regression

$$\mathbf{w} \gets \mathbf{w} - \eta(z_i - y_i)\mathbf{x}_i \tag{14.20}$$

có thể được tổng quát thành

$$\mathbf{W} \gets \mathbf{W} - \eta\mathbf{x}_i(\mathbf{z}_i - \mathbf{y}_i)^T \tag{14.21}$$

Với $\mathbf{W}$, $\mathbf{y}_i$, $\mathbf{z}_i$ lần lượt là ma trận trọng số, vector (cột) output *thật* với toàn bộ các bộ phân lớp nhị phân tương ứng với điểm dữ liệu $\mathbf{x}_i$, và vector output tìm được của networks tại thời điểm đang xét nếu đầu vào mỗi network là $\mathbf{x}_i$. Chú ý rằng vector $\mathbf{y}_i$ là một vector nhị phân, vector $\mathbf{z}_i$ gồm các phần tử nằm trong khoảng $(0, 1)$.

<figure id="fig-14-9">
  <img src="/figures/ch14/fig-14-9.jpg" alt="Hình 14.9 Mô hình neural networks cho các kỹ thuật dùng bộ phân lớp nhị phân">
  <figcaption><strong>Hình 14.9:</strong> Mô hình neural networks cho các kỹ thuật sử dụng các bộ phân lớp nhị phân cho bài toán phân lớp đa lớp.</figcaption>
</figure>

[^1]: Đường này chỉ khác với activation function của PLA ở chỗ hai class là 0 và 1 thay vì -1 và 1.
