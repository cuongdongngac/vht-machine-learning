---
title: "Chương 13: Perceptron learning algorithm"
description: "Chương 13: Perceptron learning algorithm — bài toán phân lớp nhị phân, hàm mất mát, quy tắc cập nhật, chứng minh hội tụ, ví dụ Python, mô hình neural network đầu tiên."
---

# Chương 13: Perceptron learning algorithm

## 13.1 Giới thiệu {#gioi-thieu}

Trong chương này, chúng ta cùng tìm hiểu một trong các thuật toán đầu tiên trong lịch sử machine learning. Đây là một thuật toán phân lớp đơn giản có tên là *perceptron learning algorithm* (PLA [Ros57]). Thuật toán này được thiết kế cho bài toán phân lớp nhị phân (*binary classification*) với chỉ hai lớp dữ liệu. Đây là nền tảng cho các thuật toán liên quan tới neural networks rồi deep learning sau này.

Giả sử có hai class đã được gán nhãn được minh họa trong <FigRef figs="13.1">Hình 13.1a</FigRef> tương ứng với tập các điểm màu xanh và tập các điểm màu đỏ. Bài toán đặt ra là từ dữ liệu của hai tập được gán nhãn cho trước, hãy xây dựng một bộ phân lớp có khả năng dự đoán được nhãn (màu) của một điểm dữ liệu mới, chẳng hạn điểm màu xám.

Nếu coi mỗi vector đặc trưng là một điểm trong không gian nhiều chiều, bài toán phân lớp có thể được coi như bài toán xác định mỗi điểm trong không gian thuộc vào lớp nào. Nói cách khác, nếu ta coi mỗi lớp *chiếm* một hoặc vài vùng lãnh thổ trong không gian, ta cần đi tìm *ranh giới* (*boundary*) giữa các vùng đó. Ranh giới đơn giản nhất trong không gian hai chiều là một đường thẳng, trong không gian ba chiều là một mặt phẳng, trong không gian nhiều chiều hơn là một *siêu mặt phẳng* hoặc *siêu phẳng* (*hyperplane*). Những ranh giới phẳng này được coi là đơn giản vì chúng có thể được biểu diễn dưới dạng toán học bằng một hàm số tuyến tính. Tất nhiên, ta đang giả sử rằng tồn tại một siêu phẳng như vậy. <FigRef figs="13.1">Hình 13.1b</FigRef> minh họa một đường thẳng phân chia hai lớp trong không gian hai chiều. Lãnh thổ của hai lớp xanh và đỏ được mô tả bởi hai nửa mặt phẳng với màu tương ứng. Trong trường hợp này, điểm dữ liệu mới hình tam giác được phân vào lớp đỏ.

<figure id="fig-13-1">
  <img src="/figures/ch13/fig-13-1.jpg" alt="Hình 13.1 Bài toán phân lớp nhị phân trong không gian hai chiều">
  <figcaption><strong>Hình 13.1:</strong> Bài toán phân lớp nhị phân trong không gian hai chiều. (a) Cho hai lớp dữ liệu vuông xanh và tròn đỏ, hãy xác định điểm dữ liệu tam giác xám thuộc lớp nào. (b) Ví dụ về một ranh giới phẳng của hai lớp, điểm tam giác được phân vào lớp đỏ với đường ranh giới này.</figcaption>
</figure>

Perceptron learning algorithm (PLA) là một thuật toán đơn giản giúp tìm một ranh giới siêu phẳng cho bài toán phân lớp nhị phân, với giả sử rằng tồn tại ranh giới phẳng đó. Nếu hai lớp dữ liệu có thể được phân chia hoàn toàn bằng một siêu phẳng, ta nói rằng hai lớp đó *linearly separable*.

## 13.2 Thuật toán perceptron {#thuat-toan-perceptron}

### 13.2.1 Cách phân lớp của perceptron learning algorithm

Giả sử $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_N] \in \mathbb{R}^{d \times N}$ là ma trận chứa các điểm dữ liệu huấn luyện mà mỗi cột $\mathbf{x}_i$ là một điểm dữ liệu trong không gian $d$ chiều. Giả sử thêm các nhãn tương ứng với từng điểm dữ liệu được lưu trong một vector hàng $\mathbf{y} = [y_1, y_2, \dots, y_N] \in \mathbb{R}^{1 \times N}$, với $y_i = 1$ nếu $\mathbf{x}_i$ thuộc lớp thứ nhất (vuông xanh) và $y_i = -1$ nếu $\mathbf{x}_i$ thuộc lớp còn lại (tròn đỏ).

Tại một thời điểm, giả sử ta tìm được ranh giới là một siêu phẳng có phương trình

$$f_{\mathbf{w}}(\mathbf{x}) = w_1x_1 + \cdots + w_dx_d + w_0 = \mathbf{w}^T\mathbf{x} + w_0 = 0 \tag{13.1}$$

với $\mathbf{w} \in \mathbb{R}^d$ là vector hệ số và $w_0$ là số hạng tự do được gọi là bias. Bằng cách sử dụng bias trick (xem Mục 7.2.4), ta có thể coi phương trình siêu phẳng là $f_{\mathbf{w}}(\mathbf{x}) = \mathbf{w}^T\mathbf{x} = 0$ với $\mathbf{x}$ ở đây được ngầm hiểu là vector đặc trưng mở rộng thêm một đặc trưng bằng 1. Vector hệ số $\mathbf{w}$ cũng chính là *vector pháp tuyến* của siêu phẳng $\mathbf{w}^T\mathbf{x} = 0$.

Trong không gian hai chiều, giả sử đường thẳng $w_1x_1 + w_2x_2 + w_0 = 0$ chính là nghiệm cần tìm như <FigRef figs="13.2">Hình 13.2a</FigRef>. Nhận xét rằng các điểm nằm về cùng một phía so với đường thẳng này sẽ làm cho hàm số $f_{\mathbf{w}}(\mathbf{x})$ mang cùng dấu. Chỉ cần đổi dấu của $\mathbf{w}$ nếu cần thiết, ta có thể giả sử các điểm nằm trong nửa mặt phẳng nền xanh mang dấu dương (+), các điểm nằm trong nửa mặt phẳng nền đỏ mang dấu âm (-). Các dấu này cũng tương đương với nhãn $y$ của mỗi nhãn. Vậy nếu $\mathbf{w}$ là một nghiệm của bài toán perceptron, với một điểm dữ liệu mới $\mathbf{x}$ chưa được gán nhãn, ta có thể xác định nhãn của nó bằng một phép toán đơn giản:

$$\text{label}(\mathbf{x}) = \begin{cases} 1 & \text{nếu } \mathbf{w}^T\mathbf{x} \ge 0 \\ -1 & \text{o.w.} \end{cases} \tag{13.2}$$

Nói cách khác, $\text{label}(\mathbf{x}) = \sgn(\mathbf{w}^T\mathbf{x})$ với sgn là hàm xác định dấu, giả sử rằng $\sgn(0) = 1$.

<figure id="fig-13-2">
  <img src="/figures/ch13/fig-13-2.jpg" alt="Hình 13.2 Ví dụ về các đường thẳng trong không gian hai chiều">
  <figcaption><strong>Hình 13.2:</strong> Ví dụ về các đường thẳng trong không gian hai chiều: (a) một nghiệm của bài toán PLA, (b) không phải nghiệm.</figcaption>
</figure>

### 13.2.2 Xây dựng hàm mất mát

Tiếp theo, chúng ta xây dựng một hàm mất mát với tham số $\mathbf{w}$ bất kỳ. Vẫn trong không gian hai chiều, giả sử đường thẳng $w_1x_1 + w_2x_2 + w_0 = 0$ được cho như <FigRef figs="13.2">Hình 13.2b</FigRef>. Các điểm được khoanh tròn là các điểm bị phân lớp lỗi (*misclassified*). Ta luôn muốn rằng không có điểm nào bị phân lớp lỗi. Một cách tự nhiên, ta có thể sử dụng hàm *đếm số lượng các điểm bị phân lớp lỗi* và tìm cách tối thiểu hàm số này.

Xét một điểm $\mathbf{x}_i$ bất kỳ với nhãn $y_i$. Nếu nó bị phân lớp lỗi, ta phải có $\sgn(\mathbf{w}^T\mathbf{x}) \ne y_i$. Vì hai giá trị này chỉ bằng 1 hoặc $-1$, ta sẽ có $y_i\sgn(\mathbf{w}^T\mathbf{x}) = -1$. Như vậy, hàm số đếm số lượng điểm bị phân lớp lỗi có thể được viết dưới dạng

$$J_1(\mathbf{w}) = \sum_{\mathbf{x}_i \in \mathcal{M}} (-y_i\sgn(\mathbf{w}^T\mathbf{x}_i)) \tag{13.3}$$

trong đó $\mathcal{M}$ ký hiệu tập các điểm bị phân lớp lỗi ứng với mỗi $\mathbf{w}$. Mục đích cuối cùng là đi tìm $\mathbf{w}$ sao cho không có điểm nào bị phân lớp lỗi, tức $J_1(\mathbf{w}) = 0$. Một điểm quan trọng, đây là một hàm số rời rạc nên rất khó được tối ưu. Chúng ta cần tìm một hàm mất mát khác để việc tối ưu khả thi hơn. Xét hàm mất mát

$$J(\mathbf{w}) = \sum_{\mathbf{x}_i \in \mathcal{M}} (-y_i\mathbf{w}^T\mathbf{x}_i) \tag{13.4}$$

Hàm $J(\mathbf{w})$ khác một chút với hàm $J_1(\mathbf{w})$ ở chỗ hàm rời rạc sgn đã được lược bỏ. Ngoài ra, khi một điểm bị phân lớp lỗi $\mathbf{x}_i$ nằm càng xa ranh giới, giá trị $-y_i\mathbf{w}^T\mathbf{x}_i$ sẽ càng lớn, nghĩa là hàm mất mát sẽ lớn lên. Vì tổng vẫn được tính trên các tập điểm bị phân lớp lỗi $\mathcal{M}$, giá trị nhỏ nhất của hàm mất mát này cũng bằng không nếu không có điểm nào bị phân lớp lỗi. Vì vậy, $J(\mathbf{w})$ được cho là tốt hơn $J_1(\mathbf{w})$ vì nó *trừng phạt rất nặng những điểm lấn sâu sang lãnh thổ của lớp kia*. Trong khi đó, $J_1()$ *trừng phạt* các điểm phân lớp lỗi một lượng như nhau bằng một, bất kể chúng gần hay xa ranh giới.

### 13.2.3 Tối ưu hàm mất mát

Tại một thời điểm, nếu ta chỉ quan tâm tới các điểm bị phân lớp lỗi thì hàm số $J(\mathbf{w})$ khả vi tại mọi $\mathbf{w}$, vậy ta có thể sử dụng gradient descent hoặc stochastic gradient descent (SGD) để tối ưu hàm mất mát này. Chúng ta sẽ giải quyết bài toán tối ưu hàm mất mát $J(\mathbf{w})$ bằng SGD bằng cách cập nhật $\mathbf{w}$ tại mỗi vòng lặp dựa trên chỉ một điểm dữ liệu. Với chỉ *một* điểm dữ liệu $\mathbf{x}_i$ bị phân lớp lỗi, hàm mất mát và đạo hàm của nó lần lượt là

$$J(\mathbf{w}; \mathbf{x}_i; y_i) = -y_i\mathbf{w}^T\mathbf{x}_i; \quad \nabla_{\mathbf{w}}J(\mathbf{w}; \mathbf{x}_i; y_i) = -y_i\mathbf{x}_i \tag{13.5}$$

Vậy quy tắc cập nhật $\mathbf{w}$ sử dụng SGD là

$$\mathbf{w} \gets \mathbf{w} - \eta(-y_i\mathbf{x}_i) = \mathbf{w} + \eta y_i\mathbf{x}_i \tag{13.6}$$

với $\eta$ là learning rate. Trong PLA, $\eta$ được chọn bằng 1. Ta có một quy tắc cập nhật rất gọn:

$$\mathbf{w}_{t+1} = \mathbf{w}_t + y_i\mathbf{x}_i \tag{13.7}$$

Nói cách khác, với mỗi điểm $\mathbf{x}_i$ bị phân lớp lỗi, bằng cách nhân điểm đó với nhãn $y_i$ của nó, lấy kết quả cộng vào $\mathbf{w}$ hiện tại, ta sẽ được $\mathbf{w}$ mới. Tiếp theo, ta thấy rằng

$$\mathbf{w}_{t+1}^T\mathbf{x}_i = (\mathbf{w}_t + y_i\mathbf{x}_i)^T\mathbf{x}_i = \mathbf{w}_t^T\mathbf{x}_i + y_i\lVert\mathbf{x}_i\rVert_2^2 \tag{13.8}$$

Nếu $y_i = 1$, vì $\mathbf{x}_i$ bị phân lớp lỗi nên $\mathbf{w}_t^T\mathbf{x}_i < 0$. Cũng vì $y_i = 1$ nên $y_i\lVert\mathbf{x}_i\rVert_2^2 = \lVert\mathbf{x}_i\rVert_2^2 \ge 1$ (chú ý $\mathbf{x}_i$ là một vector đặc trưng *mở rộng* với một phần tử bằng 1). Từ đó suy ra $\mathbf{w}_{t+1}^T\mathbf{x}_i > \mathbf{w}_t^T\mathbf{x}_i$. Nói cách khác, $-y_i\mathbf{w}_{t+1}^T\mathbf{x}_i < -y_i\mathbf{w}_t^T\mathbf{x}_i$. Điều tương tự cũng xảy ra với $y_i = -1$. Việc này chỉ ra rằng đường thẳng được mô tả bởi $\mathbf{w}_{t+1}$ có xu hướng khiến hàm mất mát tại điểm bị phân lớp lỗi $\mathbf{x}_i$ giảm đi. *Chú ý rằng việc này không đảm bảo hàm mất mát trên toàn bộ dữ liệu sẽ giảm, vì rất có thể đường thẳng mới sẽ làm cho một điểm lúc trước được phân lớp đúng trở thành một điểm bị phân lớp sai. Tuy nhiên, thuật toán này được đảm bảo sẽ hội tụ sau một số hữu hạn bước.* Thuật toán perceptron được tóm tắt dưới đây.

<CalloutBox type="note" badge="Algorithm · Thuật toán" title="Thuật toán 13.1: Perceptron">

1. *Tại thời điểm $t = 0$, chọn ngẫu nhiên một vector hệ số $\mathbf{w}_0$.*
2. *Tại thời điểm $t$, nếu không có điểm dữ liệu nào bị phân lớp lỗi, dừng thuật toán.*
3. *Giả sử $\mathbf{x}_i$ là một điểm bị phân lớp lỗi. Cập nhật*

$$\mathbf{w}_{t+1} = \mathbf{w}_t + y_i\mathbf{x}_i$$

4. *Thay đổi $t = t + 1$ rồi quay lại Bước 2.*

</CalloutBox>

### 13.2.4 Chứng minh hội tụ

Gọi $\mathbf{w}^*$ là một nghiệm của bài toán phân lớp nhị phân với hai lớp linearly separable. Nghiệm này luôn tồn tại khi hai lớp là linearly separable. Ta sẽ chứng minh Thuật toán 13.1 kết thúc sau một số hữu hạn bước bằng phản chứng.

Giả sử ngược lại, tồn tại một $\mathbf{w}$ mà Thuật toán 13.1 chạy mãi mãi. Trước hết ta thấy rằng, với $\alpha > 0$ bất kỳ, nếu $\mathbf{w}^*$ là nghiệm, $\alpha\mathbf{w}^*$ cũng là nghiệm của bài toán. Xét dãy số không âm $u_\alpha(t) = \lVert\mathbf{w}_t - \alpha\mathbf{w}^*\rVert_2^2$. Theo giả thiết phản chứng, tồn tại một điểm bị phân lớp lỗi khi dùng nghiệm $\mathbf{w}_t$. Giả sử đó là điểm $\mathbf{x}_i$ với nhãn $y_i$. Ta có

<div class="math-chain">

$$u_\alpha(t + 1) = \lVert\mathbf{w}_{t+1} - \alpha\mathbf{w}^*\rVert_2^2 \tag{13.9}$$

$$\phantom{u_\alpha(t + 1)} = \lVert\mathbf{w}_t + y_i\mathbf{x}_i - \alpha\mathbf{w}^*\rVert_2^2 \tag{13.10}$$

$$\phantom{u_\alpha(t + 1)} = \lVert\mathbf{w}_t - \alpha\mathbf{w}^*\rVert_2^2 + y_i^2\lVert\mathbf{x}_i\rVert_2^2 + 2y_i\mathbf{x}_i^T(\mathbf{w}_t - \alpha\mathbf{w}^*) \tag{13.11}$$

$$\phantom{u_\alpha(t + 1)} < u_\alpha(t) + \lVert\mathbf{x}_i\rVert_2^2 - 2\alpha y_i\mathbf{x}_i^T\mathbf{w}^* \tag{13.12}$$

</div>

Dấu nhỏ hơn ở dòng cuối là vì $y_i^2 = 1$ và $2y_i\mathbf{x}_i^T\mathbf{w}_t < 0$. Nếu tiếp tục đặt

$$\beta^2 = \max_{i=1,2,\ldots,N} \lVert\mathbf{x}_i\rVert_2^2, \quad \gamma = \min_{i=1,2,\ldots,N} y_i\mathbf{x}_i^T\mathbf{w}^* \tag{13.13}$$

và chọn $\alpha = \frac{\beta^2}{\gamma}$, ta sẽ có $0 \le u_\alpha(t + 1) < u_\alpha(t) + \beta^2 - 2\alpha\gamma = u_\alpha(t) - \beta^2$. Ta có thể chọn giá trị này vì (13.12) đúng với $\alpha$ bất kỳ. Điều này chỉ ra rằng nếu luôn có điểm bị phân lớp lỗi thì dãy $u_\alpha(t)$ là một dãy giảm, bị chặn dưới bởi 0, và phần tử sau kém phần tử trước ít nhất một lượng là $\beta^2 > 0$. Điều vô lý này chứng tỏ đến một lúc nào đó sẽ không còn điểm nào bị phân lớp lỗi. Nói cách khác, thuật toán perceptron hội tụ sau một số hữu hạn bước.

## 13.3 Ví dụ và minh họa trên Python {#vi-du-python}

Thuật toán 13.1 có thể được triển khai như sau:

```python
import numpy as np
def predict(w, X):
    ''' predict label of each row of X, given w
    X: a 2-d numpy array of shape (N, d), each row is a datapoint
    w_init: a 1-d numpy array of shape (d) '''
    return np.sign(X.dot(w))
def perceptron(X, y, w_init):
    ''' perform perceptron learning algorithm
    X: a 2-d numpy array of shape (N, d), each row is a datapoint
    y: a 1-d numpy array of shape (N), label of each row of X. y[i] = 1/-1
    w_init: a 1-d numpy array of shape (d) '''
    w = w_init
    while True:
        pred = predict(w, X)
        # find indexes of misclassified points
        mis_idxs = np.where(np.equal(pred, y) == False)[0]
        # number of misclassified points
        num_mis = mis_idxs.shape[0]
        if num_mis == 0: # no more misclassified points
            return w
        # random pick one misclassified point
        random_id = np.random.choice(mis_idxs, 1)[0]
        # update w
        w = w + y[random_id]*X[random_id]
```

<figure id="fig-13-3">
  <img src="/figures/ch13/fig-13-3.jpg" alt="Hình 13.3 Minh họa thuật toán perceptron">
  <figcaption><strong>Hình 13.3:</strong> Minh họa thuật toán perceptron. Các điểm màu lam thuộc lớp 1, các điểm màu đỏ thuộc lớp −1. Tại mỗi vòng lặp, đường thẳng màu đen là đường ranh giới. Vector màu lục là <em>w<sub>t</sub></em>. Điểm được khoanh tròn là một điểm bị phân lớp lỗi <em>x<sub>i</sub></em>. Vector màu cam thể hiện vector <em>x<sub>i</sub></em>. Vector màu đỏ chính là <em>w<sub>t+1</sub></em>. Nếu <em>y<sub>i</sub></em> = 1 (màu lam), vector màu đỏ bằng tổng hai vector kia. Nếu <em>y<sub>i</sub></em> = −1, vector màu đỏ bằng hiệu hai vector kia.</figcaption>
</figure>

Trong đó, hàm `predict(w, X)` dự đoán nhãn của mỗi hàng của `X` dựa trên công thức (13.2). Hàm `perceptron(X, y, w_init)` thực hiện thuật toán PLA với tập dữ liệu `X`, nhãn `y` và nghiệm ban đầu `w_init`.

Để kiểm tra đoạn code trên, ta áp dụng nó vào một ví dụ với dữ liệu trong không gian hai chiều như dưới đây.

```python
means = [[-1, 0], [1, 0]]
cov = [[.3, .2], [.2, .3]]
N = 10
X0 = np.random.multivariate_normal(means[0], cov, N)
X1 = np.random.multivariate_normal(means[1], cov, N)

X = np.concatenate((X0, X1), axis = 0)
y = np.concatenate((np.ones(N), -1*np.ones(N)))

Xbar = np.concatenate((np.ones((2*N, 1)), X), axis = 1)
w_init = np.random.randn(Xbar.shape[1])
w = perceptron(Xbar, y, w_init)
```

Mỗi lớp có 10 phần tử, là các vector ngẫu nhiên lấy theo phân phối chuẩn có ma trận hiệp phương sai `cov` và vector kỳ vọng được lưu trong `means`. <FigRef figs="13.3">Hình 13.3</FigRef> minh họa nghiệm sau mỗi vòng lặp. Ta thấy rằng perceptron cho bài toán này hội tụ chỉ sau sáu vòng lặp.

<figure id="fig-13-4">
  <img src="/figures/ch13/fig-13-4.jpg" alt="Hình 13.4 Biểu diễn perceptron và linear regression dưới dạng neural network">
  <figcaption><strong>Hình 13.4:</strong> Biểu diễn perceptron và linear regression dưới dạng neural network. (a) perceptron đầy đủ, (b) perceptron thu gọn, (c) linear regression thu gọn.</figcaption>
</figure>

## 13.4 Mô hình neural network đầu tiên {#neural-network-dau-tien}

Hàm số dự đoán đầu ra của perceptron $\text{label}(\mathbf{x}) = \sgn(\mathbf{w}^T\mathbf{x})$ có thể được mô tả trên <FigRef figs="13.4">Hình 13.4a</FigRef>. Đây chính là dạng đơn giản của neural network.

Đầu vào của network $\mathbf{x}$ được minh họa bằng các *node* màu lục với node $x_0$ luôn luôn bằng 1. Tập hợp các node màu lục được gọi là *tầng đầu vào* (*input layer*). Số node trong input layer là $d + 1$. Đôi khi node $x_0 = 1$ này được ẩn đi. Các trọng số $w_0, w_1, \dots, w_d$ được gán vào các mũi tên đi tới node $z = \sum_{i=0}^d w_ix_i = \mathbf{w}^T\mathbf{x}$. Node $y = \sgn(z)$ là *output* của network. Ký hiệu hình chữ Z ngược màu lam trong node $y$ thể hiện đồ thị của hàm sgn. Hàm $y = \sgn(z)$ đóng vai trò là một *hàm kích hoạt* (*activation function*). Dữ liệu đầu vào được đặt vào input layer, lấy tổng có trọng số lưu vào biến $z$ rồi đi qua hàm kích hoạt để có kết quả ở $y$. Đây chính là dạng đơn giản nhất của một neural network. Perceptron cũng có thể được vẽ giản lược như <FigRef figs="13.4">Hình 13.4b</FigRef>, với ẩn ý rằng dữ liệu ở input layer được lấy tổng có trọng số trước khi đi qua hàm lấy dấu $y = \sgn(z)$.

Các neural network có thể có một hoặc nhiều node ở output tạo thành một *tầng đầu ra* (*output layer*), hoặc có thể có thêm các layer trung gian giữa *input layer* và *output layer*, được gọi là *tầng ẩn* (*hidden layer*). Các neural network thường có nhiều hidden layer và các layer có thể có các hàm kích hoạt khác nhau. Chúng ta sẽ đi sâu vào các neural network với nhiều hidden layer ở Chương 16. Trước đó, chúng ta sẽ tìm hiểu các neural network đơn giản hơn không có hidden layer.

Để ý rằng nếu ta thay *activation function* bởi hàm *identity* $y = z$, ta sẽ có một neural network mô tả linear regression như <FigRef figs="13.4">Hình 13.4c</FigRef>. Với đường thẳng chéo màu xanh thể hiện đồ thị hàm số $y = z$. Các trục tọa độ đã được lược bỏ.

Mô hình perceptron ở trên khá giống với một node nhỏ của dây thần kinh sinh học như <FigRef figs="13.5">Hình 13.5</FigRef>.

<figure id="fig-13-5">
  <img src="/figures/ch13/fig-13-5.jpg" alt="Hình 13.5 Cấu trúc của một neuron thần kinh sinh học">
  <figcaption><strong>Hình 13.5:</strong> Cấu trúc của một neuron thần kinh sinh học. Nguồn: <em>Single-Layer Neural Networks and Gradient Descent</em> (<a href="https://goo.gl/RjBREb">https://goo.gl/RjBREb</a>).</figcaption>
</figure>

Dữ liệu từ nhiều dây thần kinh (tương tự như $x_i$) đi về một *cell nucleus*. *Cell nucleus* đóng vai trò như bộ lấy tổng có trọng số $\sum_{i=0}^d w_ix_i$. Thông tin này sau đó được tổng hợp (tương tự như hàm kích hoạt) và đưa ra ở output. Tên gọi *neural network* hoặc *artificial neural network* được khởi nguồn từ đây.

## 13.5 Thảo luận {#thao-luan}

**PLA có thể cho vô số nghiệm khác nhau.** Nếu hai lớp dữ liệu là linearly separable thì có vô số đường thẳng ranh giới của hai lớp dữ liệu đó như trên <FigRef figs="13.6">Hình 13.6a</FigRef>. Tất cả các đường thẳng màu đen đều có thể đóng vai trò là đường ranh giới. Tuy nhiên, các đường khác nhau sẽ quyết định điểm hình tam giác thuộc các lớp khác nhau. Trong các đường đó, đường nào là tốt nhất? Và định nghĩa “tốt nhất” được hiểu theo nghĩa nào? Các câu hỏi này sẽ được thảo luận kỹ hơn trong Chương 26.

**PLA đòi hỏi hai lớp dữ liệu phải linearly separable.** <FigRef figs="13.6">Hình 13.6b</FigRef> mô tả hai lớp dữ liệu *tương đối* linearly separable. Mỗi lớp có một điểm coi như *nhiễu* nằm lẫn trong các điểm của lớp kia. PLA sẽ không làm việc, tức không bao giờ dừng lại, trong trường hợp này vì với mọi đường thẳng ranh giới, luôn có ít nhất hai điểm bị phân lớp lỗi.

Trong một chừng mực nào đó, đường thẳng màu đen vẫn có thể coi là một nghiệm tốt vì nó đã giúp phân loại chính xác hầu hết các điểm. Việc không hội tụ với dữ liệu *gần* linearly separable chính là một nhược điểm lớn của PLA.

Nhược điểm này có thể được khắc phục bằng *pocket algorithm* dưới đây.

<figure id="fig-13-6">
  <img src="/figures/ch13/fig-13-6.jpg" alt="Hình 13.6 PLA có thể cho vô số nghiệm hoặc vô nghiệm">
  <figcaption><strong>Hình 13.6:</strong> Với bài toán phân lớp nhị phân, PLA có thể (a) cho vô số nghiệm, hoặc (b) vô nghiệm thậm chí với chỉ một nhiễu nhỏ.</figcaption>
</figure>

**Pocket algorithm [AMMIL12]:** một cách tự nhiên, nếu có một vài *nhiễu*, ta sẽ đi tìm một đường thẳng phân chia hai class sao cho có ít điểm bị phân lớp lỗi nhất. Việc này có thể được thực hiện thông qua PLA với một chút thay đổi nhỏ:

1. Giới hạn số lượng vòng lặp của PLA. Đặt nghiệm $\mathbf{w}$ sau vòng lặp đầu tiên và số điểm bị phân lớp lỗi vào trong *túi quần* (*pocket*).
2. Mỗi lần cập nhật nghiệm $\mathbf{w}_t$ mới, ta đếm xem có bao nhiêu điểm bị phân lớp lỗi. So sánh số điểm bị phân lớp lỗi này với số điểm bị phân lớp lỗi trong *pocket*, nếu nhỏ hơn thì lấy nghiệm cũ ra, đặt nghiệm mới này vào. Lặp lại bước này đến khi hết số vòng lặp.

Thuật toán này giống với thuật toán tìm phần tử nhỏ nhất trong một mảng một chiều.

Source code cho chương này có thể được tìm thấy tại <https://goo.gl/tisSTq>.
