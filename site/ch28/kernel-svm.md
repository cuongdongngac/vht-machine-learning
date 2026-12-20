---
title: "Chương 28: Kernel support vector machine"
description: "Chương 28: Kernel support vector machine — ý tưởng biến đổi không gian, cơ sở toán học và kernel trick, điều kiện Mercer, các hàm kernel thông dụng (linear, poly, rbf, sigmoid) và ví dụ minh họa với XOR, dữ liệu gần phân biệt tuyến tính và MNIST."
---

# Chương 28: Kernel support vector machine

## 28.1 Giới thiệu {#gioi-thieu}

Có một sự tương ứng thú vị giữa hai nhóm thuật toán phân lớp phổ biến nhất, neural network và support vector machine. Chúng đều bắt đầu từ bài toán phân lớp với hai lớp dữ liệu *linearly separable*, tiếp theo đến hai lớp *gần như linear separable*, đến bài toán với nhiều lớp dữ liệu, rồi các bài toán với các lớp hoàn toàn không *linearly separable*. Sự tương ứng được cho trong [Bảng 28.1](#bang-28-1).

<div id="bang-28-1">

**Bảng 28.1**: Sự tương đồng giữa neural network và support vector machine

| Neural network | Support vector machine | Tính chất chung |
| --- | --- | --- |
| PLA | Hard-margin SVM | Hai lớp là *linearly separable* |
| Logistic regression | Soft-margin SVM | Hai lớp là *gần linearly separable* |
| Softmax regression | Multi-class SVM | Nhiều lớp dữ liệu (ranh giới là các siêu phẳng) |
| Multi-layer perceptron | Kernel SVM | Bài toán phân lớp với biên không *linearly separable* |

</div>

Trong chương này, chúng ta cùng thảo luận về Kernel SVM, tức việc áp dụng SVM lên bài toán mà dữ liệu giữa hai lớp là hoàn toàn *không linear separable*. Bài toán phân biệt nhiều lớp dữ liệu sẽ được thảo luận trong chương tiếp theo.

Ý tưởng cơ bản của Kernel SVM và các phương pháp kernel nói chung là tìm một phép biến đổi dữ liệu *không linearly separable* ở một không gian sang một không gian mới. Ở không gian mới này, dữ liệu trở nên *linearly separable* hoặc *gần linearly separable*, và vì vậy, bài toán phân lớp có thể được giải quyết bằng hard/soft-margin SVM.

Xét ví dụ trên <FigRef figs="28.1">Hình 28.1</FigRef> với việc biến dữ liệu không *linearly separable* trong không gian hai chiều thành *linearly separable* trong không gian ba chiều bằng cách giới thiệu thêm một chiều mới. Để xem ví dụ này một cách sinh động hơn, bạn có thể xem clip đi kèm với blog *Machine Learning cơ bản* tại <https://goo.gl/3wMHyZ>.

<figure id="fig-28-1">
  <img src="/figures/ch28/fig-28-1.jpg" alt="Hình 28.1 Ví dụ về Kernel SVM">
  <figcaption><strong>Hình 28.1:</strong> Ví dụ về Kernel SVM. (a) Dữ liệu của hai lớp là <em>không phân biệt tuyến tính</em> trong không gian hai chiều. (b) Nếu coi thêm chiều thứ ba là một hàm số của hai chiều còn lại <em>z</em> = <em>x</em><sup>2</sup> + <em>y</em><sup>2</sup>, các điểm dữ liệu sẽ được phân bố trên một mặt parabolic và đã hai lớp trở nên <em>linearly separable</em>. Mặt phẳng màu vàng là mặt phân chia, có thể tìm được bởi một hard/soft-margin SVM. (c) Giao điểm của mặt phẳng tìm được và mặt parabolic là một đường ellipse, khi chiếu toàn bộ dữ liệu cũng như đường ellipse này xuống không gian hai chiều ban đầu, ta đã tìm được đường phân chia hai lớp.</figcaption>
</figure>

Nói một cách toán học, kernel SVM là phương pháp đi tìm một hàm số biến đổi dữ liệu $\mathbf{x}$ từ không gian đặc trưng ban đầu thành dữ liệu trong một không gian mới bằng một hàm số $\Phi(\mathbf{x})$. Trong ví dụ này, hàm $\Phi()$ đơn giản là giới thiệu thêm một chiều dữ liệu mới là một hàm số của các thành phần đặc trưng đã biết. Hàm số này cần thỏa mãn: trong không gian mới, dữ liệu giữa hai lớp là *linearly separable* hoặc *gần như linearly separable*. Khi đó, ta có thể dùng các bộ phân lớp tuyến tính thông thường như PLA, logistic regression, hay hard/soft margin SVM.

Các hàm $\Phi(\mathbf{x})$ thường tạo ra dữ liệu mới có số chiều cao hơn số chiều của dữ liệu ban đầu, thậm chí là vô hạn chiều. Nếu tính toán các hàm này trực tiếp, chắc chắn chúng ta sẽ gặp các vấn đề về bộ nhớ và hiệu năng tính toán. Có một cách tiếp cận là sử dụng các hàm *kernel* mô tả quan hệ giữa hai điểm dữ liệu bất kỳ trong không gian mới, thay vì đi tính toán trực tiếp biến đổi của từng điểm dữ liệu trong không gian mới. Kỹ thuật này được xây dựng dựa trên quan sát về các bài toán đối ngẫu của hard/soft margin SVM.

Nếu phải so sánh, ta có thể thấy rằng các hàm *kernel* có chức năng tương tự như các hàm *activation* trong neural network vì chúng đều giúp giải quyết các bài toán với dữ liệu không *linearly separable*. Trong [Mục 28.2](#co-so-toan-hoc), chúng ta cùng tìm hiểu cơ sở toán học của Kernel SVM, [Mục 28.3](#ham-so-kernel) sẽ giới thiệu một số hàm *kernel* thường được sử dụng.

## 28.2 Cơ sở toán học {#co-so-toan-hoc}

Cùng nhắc lại bài toán đối ngẫu trong soft-margin SVM cho dữ liệu *gần linearly separable*:

$$
\begin{aligned}
& \boldsymbol{\lambda} = \arg\max_{\boldsymbol{\lambda}} \sum_{n=1}^{N} \lambda_n - \frac{1}{2} \sum_{n=1}^{N} \sum_{m=1}^{N} \lambda_n \lambda_m y_n y_m \mathbf{x}_n^T \mathbf{x}_m \\
\text{thoả mãn:} \quad & \sum_{n=1}^{N} \lambda_n y_n = 0 \\
& 0 \le \lambda_n \le C, \quad \forall n = 1, 2, \dots, N
\end{aligned} \tag{28.1}
$$

trong đó, $N$ là số cặp điểm dữ liệu trong tập huấn luyện; $\mathbf{x}_n$ là vector đặc trưng của dữ liệu thứ $n$ trong tập training; $y_n$ là *nhãn* của điểm dữ liệu thứ $n$, bằng 1 hoặc -1; $\lambda_n$ là nhân tử Lagrange ứng với điểm dữ liệu thứ $n$; và $C$ là một hằng số dương giúp cân đối độ lớn của *margin* và *sự hy sinh* của các điểm nằm trong vùng *không an toàn*. Khi $C = \infty$ hoặc rất lớn, soft-margin SVM trở thành hard-margin SVM.

Sau khi giải được $\lambda$ cho bài toán (28.1), *nhãn* của một điểm dữ liệu mới sẽ được xác định bởi

$$
\text{class}(\mathbf{x}) = \text{sgn}\left\{\sum_{m \in \mathcal{S}} \lambda_m y_m \mathbf{x}_m^T \mathbf{x} + \frac{1}{N_{\mathcal{M}}} \sum_{n \in \mathcal{M}} \left(y_n - \sum_{m \in \mathcal{S}} \lambda_m y_m \mathbf{x}_m^T \mathbf{x}_n\right)\right\} \tag{28.2}
$$

trong đó, $\mathcal{M} = \{n : 0 < \lambda_n < C\}$ là tập hợp những điểm nằm trên các *margin*; $\mathcal{S} = \{n : 0 < \lambda_n\}$ là tập hợp các *support vector*; và $N_{\mathcal{M}}$ là số phần tử của $\mathcal{M}$.

Với dữ liệu thực tế, rất khó để có dữ liệu *gần phân biệt tuyến tính*, vì vậy nghiệm của bài toán (28.1) có thể không thực sự tạo ra một bộ phân lớp tốt. Giả sử rằng ta có thể tìm được hàm số $\Phi()$ sao cho sau khi được biến đổi sang không gian mới, mỗi điểm dữ liệu $\mathbf{x}$ trở thành $\Phi(\mathbf{x})$, và trong không gian mới này, dữ liệu trở nên *gần phân biệt tuyến tính*. Lúc này, *hy vọng rằng* nghiệm của bài toán soft-margin SVM sẽ cho chúng ta một bộ phân lớp tốt hơn.

Trong không gian mới, bài toán (28.1) trở thành:

$$
\begin{aligned}
& \boldsymbol{\lambda} = \arg\max_{\boldsymbol{\lambda}} \sum_{n=1}^{N} \lambda_n - \frac{1}{2} \sum_{n=1}^{N} \sum_{m=1}^{N} \lambda_n \lambda_m y_n y_m \Phi(\mathbf{x}_n)^T \Phi(\mathbf{x}_m) \\
\text{thoả mãn:} \quad & \sum_{n=1}^{N} \lambda_n y_n = 0 \\
& 0 \le \lambda_n \le C, \quad \forall n = 1, 2, \dots, N
\end{aligned} \tag{28.3}
$$

và *nhãn* của một điểm dữ liệu mới được xác định bởi dấu của biểu thức

$$
\mathbf{w}^T \Phi(\mathbf{x}) + b = \sum_{m \in \mathcal{S}} \lambda_m y_m \Phi(\mathbf{x}_m)^T \Phi(\mathbf{x}) + \frac{1}{N_{\mathcal{M}}} \sum_{n \in \mathcal{M}} \left(y_n - \sum_{m \in \mathcal{S}} \lambda_m y_m \Phi(\mathbf{x}_m)^T \Phi(\mathbf{x}_n)\right) \tag{28.4}
$$

Như đã nói ở trên, việc tính toán trực tiếp $\Phi(\mathbf{x})$ cho mỗi điểm dữ liệu có thể sẽ tốn rất nhiều bộ nhớ và thời gian vì số chiều của $\Phi(\mathbf{x})$ thường là rất lớn, có thể là vô hạn. Thêm nữa, để tìm *nhãn* của một điểm dữ liệu mới $\mathbf{x}$, ta lại phải tìm biến đổi của nó $\Phi(\mathbf{x})$ trong không gian mới rồi lấy tích vô hướng của nó với tất cả các $\Phi(\mathbf{x}_m)$ với $m$ trong tập hợp support. Để tránh việc này, ta quan sát thấy một điều thú vị sau đây.

Trong bài toán (28.3) và biểu thức (28.4), chúng ta không cần tính trực tiếp $\Phi(\mathbf{x})$ cho mọi điểm dữ liệu. Chúng ta chỉ cần tính được $\Phi(\mathbf{x})^T \Phi(\mathbf{z})$ dựa trên hai điểm dữ liệu $\mathbf{x}, \mathbf{z}$ bất kỳ. Vì vậy, ta có thể không cần xác định hàm $\Phi(.)$ mà chỉ cần xác định một hàm $k(\mathbf{x}, \mathbf{z}) = \Phi(\mathbf{x})^T \Phi(\mathbf{z})$. Kỹ thuật này còn được gọi là *kernel trick*. Những phương pháp dựa trên kỹ thuật này, tức thay vì trực tiếp tính tọa độ của một điểm trong không gian mới, ta đi tính tích vô hướng giữa hai điểm trong không gian mới, được gọi chung là *kernel method*.

Lúc này, bằng cách định nghĩa *hàm kernel* $k(\mathbf{x}, \mathbf{z}) = \Phi(\mathbf{x})^T \Phi(\mathbf{z})$, ta có thể viết lại bài toán (28.3) và biểu thức (28.4) như sau:

$$
\begin{aligned}
& \boldsymbol{\lambda} = \arg\max_{\boldsymbol{\lambda}} \sum_{n=1}^{N} \lambda_n - \frac{1}{2} \sum_{n=1}^{N} \sum_{m=1}^{N} \lambda_n \lambda_m y_n y_m k(\mathbf{x}_n, \mathbf{x}_m) \\
\text{thoả mãn:} \quad & \sum_{n=1}^{N} \lambda_n y_n = 0 \\
& 0 \le \lambda_n \le C, \quad \forall n = 1, 2, \dots, N
\end{aligned} \tag{28.5}
$$

và

$$
\sum_{m \in \mathcal{S}} \lambda_m y_m k(\mathbf{x}_m, \mathbf{x}) + \frac{1}{N_{\mathcal{M}}} \sum_{n \in \mathcal{M}} \left(y_n - \sum_{m \in \mathcal{S}} \lambda_m y_m k(\mathbf{x}_m, \mathbf{x}_n)\right) \tag{28.6}
$$

**Ví dụ:** Xét phép biến đổi một điểm dữ liệu trong không gian hai chiều $\mathbf{x} = [x_1, x_2]^T$ thành một điểm trong không gian 5 chiều $\Phi(\mathbf{x}) = [1, \sqrt{2}x_1, \sqrt{2}x_2, x_1^2, \sqrt{2}x_1 x_2, x_2^2]^T$. Ta có:

$$
\begin{align}
\Phi(\mathbf{x})^T \Phi(\mathbf{z}) &= [1, \sqrt{2}x_1, \sqrt{2}x_2, x_1^2, \sqrt{2}x_1 x_2, x_2^2][1, \sqrt{2}z_1, \sqrt{2}z_2, z_1^2, \sqrt{2}z_1 z_2, z_2^2]^T \tag{28.7} \\
&= 1 + 2x_1 z_1 + 2x_2 z_2 + x_1^2 z_1^2 + 2x_1 z_1 x_2 z_2 + x_2^2 z_2^2 \tag{28.8} \\
&= (1 + x_1 z_1 + x_2 z_2)^2 = (1 + \mathbf{x}^T \mathbf{z})^2 = k(\mathbf{x}, \mathbf{z}) \tag{28.9}
\end{align}
$$

Trong ví dụ này, rõ ràng rằng việc tính toán hàm kernel $k(\mathbf{x}, \mathbf{z}) = (1 + \mathbf{x}^T \mathbf{z})^2$ cho hai điểm dữ liệu dễ dàng hơn việc tính từng $\Phi(.)$ rồi nhân chúng với nhau. Hơn nữa, giá trị thu được là một số vô hướng thay vì phải lưu hai vector năm chiều $\Phi(\mathbf{x}), \Phi(\mathbf{z})$.

Vậy những hàm số kernel cần có những tính chất gì, và những hàm như thế nào được sử dụng trong thực tế?

## 28.3 Hàm số kernel {#ham-so-kernel}

### 28.3.1 Tính chất của các hàm kernel

Không phải hàm $k()$ bất kỳ nào cũng được sử dụng. Các hàm kernel cần có các tính chất:

- Đối xứng: $k(\mathbf{x}, \mathbf{z}) = k(\mathbf{z}, \mathbf{x})$, vì tích vô hướng của hai vector có tính đối xứng.
- *Về lý thuyết*, hàm kernel cần thỏa mãn điều kiện Mercer[^1]:

  $$
  \sum_{n=1}^{N} \sum_{m=1}^{N} k(\mathbf{x}_m, \mathbf{x}_n) c_n c_m \ge 0, \quad \forall c_i \in \mathbb{R}, \ i = 1, 2, \dots, N \tag{28.10}
  $$

  Với mọi tập hữu hạn các vector $\mathbf{x}_1, \dots, \mathbf{x}_n$. Tính chất này để đảm bảo cho việc hàm mục tiêu của bài toán đối ngẫu (28.5) là *lồi*. Thật vậy, nếu một hàm kernel thỏa mãn điều kiện (28.10), xét $c_n = y_n \lambda_n$, ta sẽ có:

  $$
  \boldsymbol{\lambda}^T \mathbf{K} \boldsymbol{\lambda} = \sum_{n=1}^{N} \sum_{m=1}^{N} k(\mathbf{x}_m, \mathbf{x}_n) y_n y_m \lambda_n \lambda_m \ge 0, \quad \forall \lambda_n \tag{28.11}
  $$

  với $\mathbf{K}$ là một ma trận đối xứng mà phần tử ở hàng thứ $n$ cột thứ $m$ của nó được định nghĩa bởi $k_{nm} = y_n y_m k(\mathbf{x}_n, \mathbf{x}_m)$. Từ (28.11) ta suy ra $\mathbf{K}$ là một ma trận nửa xác định dương. Vì vậy, bài toán tối ưu (28.5) có ràng buộc là lồi và hàm mục tiêu là một hàm lồi (một quadratic form). Vì vậy chúng ta có thể giải quyết bài toán này một cách hiệu quả.

- *Trong thực hành*, có một vài hàm số $k()$ không thỏa mãn điều kiện Mercer nhưng vẫn cho kết quả chấp nhận được. Những hàm số này vẫn được gọi là kernel. Trong bài viết này, chúng ta chỉ tập trung vào các hàm kernel thông dụng và có sẵn trong các thư viện.

Việc giải quyết bài toán (28.5) hoàn toàn tương tự như bài toán đối ngẫu của soft-margin SVM, chúng ta sẽ không bàn tới trong chương này. Thay vào đó, các hàm kernel thông dụng và hiệu năng của chúng trong các bài toán thực tế sẽ được thảo luận. Việc này sẽ được thực hiện thông qua các ví dụ và cách sử dụng thư viện sklearn.

### 28.3.2 Một số hàm kernel thông dụng

#### Linear

Đây là trường hợp đơn giản với kernel chính tích vô hướng của hai vector: $k(\mathbf{x}, \mathbf{z}) = \mathbf{x}^T \mathbf{z}$. Hàm số này, như đã chứng minh trong Chương 26, thỏa mãn điều kiện (28.10).

Khi sử dụng `sklearn.svm.SVC`, kernel này được chọn bằng cách chọn `kernel = 'linear'`.

#### Polynomial

Hàm kernel của polynomial có dạng

$$
k(\mathbf{x}, \mathbf{z}) = (r + \gamma \mathbf{x}^T \mathbf{z})^d \tag{28.12}
$$

Với $d$ là một số dương, là bậc của đa thức. $d$ có thể không là số tự nhiên vì mục đích chính của ta không phải là bậc của đa thức mà là cách tính kernel. Polynomial kernel có thể được dùng để mô tả hầu hết các đa thức có bậc không vượt quá $d$ nếu $d$ là một số tự nhiên.

Khi sử dụng thư viện `sklearn`, kernel này được chọn bằng cách đặt `kernel = 'poly'`. Bạn đọc được khuyến khích đọc tài liệu chính thức trong scikit-learn tại <https://goo.gl/QvtFc9>.

#### Radial basic function

Radial basic function (RBF) kernel hay Gaussian kernel được sử dụng nhiều nhất trong thực tế, và là lựa chọn mặc định trong sklearn. Nó được định nghĩa bởi

$$
k(\mathbf{x}, \mathbf{z}) = \exp(-\gamma\|\mathbf{x} - \mathbf{z}\|_2^2), \quad \gamma > 0 \tag{28.13}
$$

Trong `sklearn`, kernel này được lựa chọn bằng cách đặt `kernel = 'rbf'`.

#### Sigmoid

Hàm dạng sigmoid cũng được sử dụng làm kernel, với

$$
k(\mathbf{x}, \mathbf{z}) = \tanh(\gamma \mathbf{x}^T \mathbf{z} + r) \tag{28.14}
$$

Trong `sklearn`, kernel này được lựa chọn bằng `kernel = 'sigmoid'`.

#### Bảng tóm tắt các kernel thông dụng

[Bảng 28.2](#bang-28-2) tóm tắt các kernel thông dụng và cách sử dụng chúng trong `sklearn`.

<div id="bang-28-2">

**Bảng 28.2**: Bảng các kernel thông dụng

| Tên `kernel` | Công thức | Thiết lập hệ số |
| --- | --- | --- |
| `'linear'` | $\mathbf{x}^T \mathbf{z}$ | không có hệ số |
| `'poly'` | $(r + \gamma \mathbf{x}^T \mathbf{z})^d$ | $d$: `degree`, $\gamma$: `gamma`, $r$: `coef0` |
| `'sigmoid'` | $\tanh(\gamma \mathbf{x}^T \mathbf{z} + r)$ | $\gamma$: `gamma`, $r$: `coef0` |
| `'rbf'` | $\exp(-\gamma \lVert \mathbf{x} - \mathbf{z} \rVert_2^2)$ | $\gamma > 0$: `gamma` |

</div>

Nếu bạn muốn sử dụng các thư viện cho C/C++, các bạn có thể tham khảo LIBSVM (<https://goo.gl/Dt7o7r>) và LIBLINEAR (<https://goo.gl/ctD7a3>).

#### Kernel tự định nghĩa

Ngoài các hàm kernel thông dụng như trên, chúng ta cũng có thể tự định nghĩa các kernel của mình như trong hướng dẫn tại <https://goo.gl/A9ajzp>.

## 28.4 Ví dụ minh họa {#vi-du-minh-hoa}

### 28.4.1 Bài toán XOR

Chúng ta cùng quay lại với bài toán XOR. Chúng ta biết rằng bài toán XOR không thể giải quyết nếu chỉ dùng một bộ phân lớp tuyến tính. Chúng ta cùng giải quyết bài toán này bằng SVM với các kernel khác nhau. Kết quả được minh hoạ trong <FigRef figs="28.2">Hình 28.2</FigRef>.

<figure id="fig-28-2">
  <img src="/figures/ch28/fig-28-2.jpg" alt="Hình 28.2 Sử dụng kernel SVM để giải quyết bài toán XOR">
  <figcaption><strong>Hình 28.2:</strong> Sử dụng kernel SVM để giải quyết bài toán XOR. (a) sigmoid kernel. (b) polynomial kernel. (c) RBF kernel. Các đường nét liền là các đường phân lớp, ứng với giá trị của biểu thức (28.6) bằng 0. Các đường nét đứt là các đường đồng mức ứng với giá trị của biểu thức (28.6) bằng ±0.5. Trong ba phương pháp, RBF cho kết quả tốt nhất vì chúng cho kết quả đối xứng, hợp lý với dữ liệu bài toán.</figcaption>
</figure>

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm

# XOR dataset and targets
X = np.array([[0, 0], [1, 1], [1, 0], [0, 1]])
y = np.array([0, 0, 1, 1])
# fit the model
for kernel in ('sigmoid', 'poly', 'rbf'):
    clf = svm.SVC(kernel=kernel, gamma=4, coef0 = 0)
    clf.fit(X, y)
```

Ta có các nhận xét đối với mỗi kernel như sau:

- `sigmoid`: nghiệm tìm được không thật tốt vì có ba trong bốn điểm nằm chính xác trên đường phân chia. Nói cách khác, nghiệm này sẽ rất *nhạy cảm với nhiễu*.
- `poly`: Nghiệm này có tốt hơn nghiệm của `sigmoid` nhưng kết quả có phần *overfitting*.
- `rbf`: Dữ liệu được tạo ra một cách đối xứng, đường phân lớp tìm được cũng tạo ra các vùng đối xứng với mỗi lớp. Nghiệm này được cho là *hợp lý hơn*. Trên thực tế, các `rbf` kernel được sử dụng nhiều nhất và cũng là lựa chọn mặc định trong hàm `sklearn.svm.SVC`.

### 28.4.2 Dữ liệu gần linearly separable

Xét một ví dụ khác với dữ liệu giữa hai lớp là *gần linearly separable* như <FigRef figs="28.3">Hình 28.3</FigRef>.

<figure id="fig-28-3">
  <img src="/figures/ch28/fig-28-3.jpg" alt="Hình 28.3 Sử dụng kernel SVM cho dữ liệu gần phân biệt tuyến tính">
  <figcaption><strong>Hình 28.3:</strong> Sử dụng kernel SVM để giải quyết bài toán với dữ liệu <em>gần phân biệt tuyến tính</em>. a) sigmoid kernel. b) polynomial kernel. c) RBF kernel. Các đường nét liền là các đường phân lớp, ứng với giá trị của biểu thức (28.6) bằng 0. Các đường nét đứt là các đường đồng mức ứng với giá trị của biểu thức (28.6) bằng ±0.5. Với bài toán này, polynomial kernel cho kết quả tốt hơn.</figcaption>
</figure>

Trong ví dụ này, `kernel = 'poly'` cho kết quả tốt hơn `kernel = 'rbf'` vì trực quan cho ta thấy rằng nửa bên phải của mặt phẳng nên hoàn toàn thuộc vào class xanh. `sigmoid` kernel cho kết quả không thực sự tốt và ít được sử dụng.

### 28.4.3 Kernel SVM cho MNIST

Tiếp theo, chúng ta cùng làm một thí nghiệm nhỏ bằng cách áp dụng SVM với RBF kernel vào bài toán phân loại 4 chữ số `0, 1, 2, 3` của tập MNIST. Trước hết, chúng ta cần lấy ra dữ liệu thuộc các chữ số này. Dữ liệu được chuẩn hoá về đoạn $[0, 1]$ bằng cách chia toàn bộ các thành phần cho 255 (giá trị cao nhất của mỗi pixel)

```python
from __future__ import print_function
import numpy as np
from sklearn import svm
from sklearn.datasets import fetch_mldata
data_dir = '../../data' # path to your data folder
mnist = fetch_mldata('MNIST original', data_home=data_dir)

X_all = mnist.data/255. # data normalization
y_all = mnist.target
digits = [0, 1, 2, 3]
ids = []
for d in digits:
    ids.append(np.where(y_all == d)[0])

selected_ids = np.concatenate(ids, axis = 0)
X = X_all[selected_ids]
y = y_all[selected_ids]
print('Number of samples = ', X.shape[0])
```

*Kết quả:*

```text
Number of samples =  28911
```

Như vậy, có khoảng 29000 điểm dữ liệu tổng cộng. Chúng ta lấy ra 24000 điểm làm tập kiểm thử, còn lại là tập huấn luyện. Bộ phân lớp kernel SVM với RBF sẽ được sử dụng.

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 24000)

model = svm.SVC(kernel='rbf', gamma=.1, coef0 = 0)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy: %.2f %%" %(100*accuracy_score(y_test, y_pred)))
```

*Kết quả:*

```text
Accuracy: 94.22 %
```

Kết quả thu được là khoảng 94%. Nếu chọn nhiều điểm dữ liệu để huấn luyện và thay đổi các tham số `gamma`, `coef0`, bạn đọc có thể sẽ thu được các kết quả tốt hơn. Đây là một bài toán *multi-class* classification, và cách giải quyết của thư viện này là *one-vs-rest*. Như đã đề cập trong Chương 14, *one-vs-rest* có nhiều hạn chế vì phải huấn luyện nhiều bộ phân lớp. Hơn nữa, với kernel SVM, việc tính toán các kernel cũng trở nên phức tạp khi lượng dữ liệu và số chiều dữ liệu tăng lên.

## 28.5 Tóm tắt {#tom-tat}

- Trong bài toán phân lớp nhị phân, nếu dữ liệu của hai lớp là *không linearly separable*, chúng ta có thể tìm cách biến đổi dữ liệu sang một không gian mới sao cho trong không gian mới ấy, dữ liệu của hai lớp là *(gần) linearly separable*.
- Việc tính toán trực tiếp hàm $\Phi()$ đôi khi phức tạp và tốn nhiều bộ nhớ. Thay vào đó, ta có thể sử dụng **kernel trick**. Trong cách tiếp cận này, ta chỉ cần tính tích vô hướng của hai vector bất kỳ trong không gian mới: $k(\mathbf{x}, \mathbf{z}) = \Phi(\mathbf{x})^T \Phi(\mathbf{z})$. Thông thường, các hàm $k(., .)$ thỏa mãn điều kiện Mercer, và được gọi là *kernel*. Cách giải bài toán SVM với kernel hoàn toàn giống với cách giải bài toán soft-margin SVM.
- Có bốn loại kernel thông dụng: `linear`, `poly`, `rbf`, `sigmoid`. Trong đó, `rbf` được sử dụng nhiều nhất và là lựa chọn mặc định trong các thư viện SVM.
- Source code cho chương này có thể được tìm thấy tại <https://goo.gl/6sbds5>.

[^1]: Xem *Kernel method–Wikipedia* (<https://goo.gl/YXct7F>)
