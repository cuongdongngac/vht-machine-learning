---
title: "Chương 27: Soft-margin support vector machine"
description: "Chương 27: Soft-margin support vector machine — biến slack, bài toán đối ngẫu Lagrange với box constraint, hệ điều kiện KKT, bài toán tối ưu không ràng buộc với hinge loss và lập trình Python."
---

# Chương 27: Soft-margin support vector machine

## 27.1 Giới thiệu {#gioi-thieu}

Giống như perceptron learning algorithm (PLA), support vector machine (SVM) *thuần* chỉ làm việc khi dữ liệu của hai lớp là *linearly separable*. Một cách tự nhiên, chúng ta cũng mong muốn rằng SVM có thể làm việc với dữ liệu *gần linearly separable* giống như logistic regression đã làm được.

Xét hai ví dụ trong <FigRef figs="27.1">Hình 27.1</FigRef>. Có hai trường hợp dễ nhận thấy SVM làm việc không hiệu quả hoặc thậm chí không làm việc

1. Trường hợp 1: Dữ liệu vẫn *linearly separable* như <FigRef figs="27.1">Hình 27.1a</FigRef> nhưng có một điểm *nhiễu* của lớp đỏ ở quá gần so với lớp xanh. Trong trường hợp này, nếu ta sử dụng SVM *thuần* thì sẽ tạo ra một *margin* rất nhỏ. Ngoài ra, đường phân lớp nằm quá gần với các điểm ở lớp xanh và quá xa các điểm thuộc lớp đỏ. Trong khi đó, nếu ta *hy sinh* điểm nhiễu này thì ta được một *margin* tốt hơn rất nhiều được mô tả bởi các đường nét đứt. SVM *thuần* vì vậy còn được coi là *nhạy cảm với nhiễu (sensitive to noise)*.
2. Trường hợp 2: Dữ liệu không *linearly separable* nhưng *gần linearly separable* như <FigRef figs="27.1">Hình 27.1b</FigRef>. Trong trường hợp này, không tồn tại đường thẳng nào hoàn toàn phân chia hai lớp dữ liệu, vì vậy bài toán tối ưu SVM trở nên vô nghiệm. Tuy nhiên, nếu *chịu hy sinh một chút* những điểm ở gần khu vực biên giới giữa hai lớp, ta vẫn có thể tạo được một đường phân chia khá tốt như đường nét đứt đậm. Các *đường support* đường nét đứt mảnh vẫn giúp tạo được một *margin* lớn cho bộ phân lớp này. Với mỗi điểm nằm *lấn* sang phía bên kia của các *đường support* tương ứng, ta gọi điểm đó rơi vào *vùng không an toàn*. Như trong hình, hai điểm màu đỏ nằm phía bên trái *đường support* của lớp đỏ được xếp vào loại không an toàn, mặc dù có một điểm đỏ vẫn nằm trong khu vực nền màu đỏ. Hai điểm màu xanh ở phía phải của *đường support* của lớp xanh thậm chí đều lấn sang phần có nền màu đỏ.

<figure id="fig-27-1" data-figs="27.1 27.1A 27.1B">
  <img src="/figures/ch27/fig-27-1.jpg" alt="Hình 27.1 Hai trường hợp khi SVM thuần làm việc không hiệu quả">
  <figcaption><strong>Hình 27.1:</strong> Hai trường hợp khi support vector machine <em>thuần</em> làm việc không hiệu quả. (a) Hai lớp vẫn linearly separable nhưng một điểm thuộc class này quá gần class kia, điểm này có thể là nhiễu. (b) Dữ liệu hai lớp không <em>linearly separable</em>, mặc dù chúng đã <em>gần linearly separable</em>.</figcaption>
</figure>

Trong cả hai trường hợp trên, *margin* tạo bởi đường phân chia và đường nét đứt mảnh còn được gọi là *soft-margin (biên mềm)*. Để phân biệt, SVM *thuần* còn được gọi là *hard-margin SVM (SVM biên cứng)*. SVM chấp nhận một vài điểm trong tập huấn luyện bị phân lớp lỗi này được gọi là *soft-margin SVM*.

Có hai cách xây dựng và giải quyết bài toán tối ưu cho *soft-margin SVM*, cả hai đều mang lại những kết quả thú vị và có thể phát triển tiếp thành các thuật toán SVM phức tạp và hiệu quả hơn như sẽ được thấy ở các chương sau của cuốn sách này. Cách giải quyết thứ nhất là giải một bài toán tối ưu có ràng buộc bằng cách giải bài toán đối ngẫu giống như *hard-margin SVM*; cách giải dựa vào bài toán đối ngẫu này là cơ sở cho phương pháp *Kernel SVM* cho dữ liệu thực sự không *linearly separable* sẽ được đề cập trong chương tiếp theo. Cách giải quyết thứ hai là đưa về một bài toán tối ưu *không* ràng buộc. Bài toán này có thể giải bằng các phương pháp gradient descent. Nhờ đó, cách giải quyết này có thể được áp dụng cho các bài toán large-scale. Ngoài ra, trong cách giải này, chúng ta sẽ làm quen với một hàm mất mát mới có tên là *hinge loss*. Hàm mất mát này có thể mở rộng ra cho bài toán *multi-class classification* sẽ được đề cập trong chương (*multi-class SVM*). Cách phát triển từ *soft-margin SVM* thành *multi-class SVM* có thể so sánh với cách phát triển từ logistic regression thành softmax regression. Tiếp theo, chúng ta cùng đi phân tích bài toán tối ưu cho *soft-margin SVM*.

## 27.2 Phân tích toán học {#phan-tich-toan-hoc}

Như đã đề cập phía trên, để có một *margin* lớn hơn trong *soft margin SVM*, ta cần *hy sinh* một vài điểm dữ liệu bằng cách chấp nhận cho chúng rơi vào vùng *không an toàn*. Tất nhiên, việc *hy sinh* này cần được hạn chế, nếu không, ta có thể tạo ra một biên cực lớn bằng cách *hy sinh* hầu hết các điểm. Vậy hàm mục tiêu nên là một sự kết hợp để tối đa *margin* cũng như tối thiểu *sự hy sinh*.

<figure id="fig-27-2">
  <img src="/figures/ch27/fig-27-2.jpg" alt="Hình 27.2 Giới thiệu các biến slack">
  <figcaption><strong>Hình 27.2:</strong> Giới thiệu các biến slack <em>ξ</em><sub><em>n</em></sub>. Với các điểm nằm ở <em>khu vực an toàn</em>, <em>ξ</em><sub><em>n</em></sub> = 0. Những điểm nằm trong vùng không an toàn, nhưng vẫn đúng phía so với đường ranh giới (đường nét đứt đậm), tương ứng với các 0 &lt; <em>ξ</em><sub><em>n</em></sub> &lt; 1, ví dụ <strong>x</strong><sub>2</sub>. Những điểm nằm ngược phía với class của chúng so với đường boundary ứng với các <em>ξ</em><sub><em>n</em></sub> &gt; 1, ví dụ như <strong>x</strong><sub>1</sub> và <strong>x</strong><sub>3</sub>.</figcaption>
</figure>

Giống như với *hard-margin SVM*, việc tối đa *margin* có thể đưa về việc tối thiểu $\|\mathbf{w}\|_2^2$. Để đong đếm *sự hy sinh*, chúng ta cùng theo dõi <FigRef figs="27.2">Hình 27.2</FigRef>. Với mỗi điểm $\mathbf{x}_n$ trong tập toàn bộ dữ liệu huấn luyện, ta *giới thiệu* thêm một biến đo *sự hy sinh* $\xi_n$ tương ứng. Biến này còn được gọi là *slack variable*. Với những điểm $\mathbf{x}_n$ nằm trong *vùng an toàn* (nằm đúng vào màu nền tương ứng và nằm ngoài khu vực *margin*), $\xi_n = 0$, tức không có sự *hy sinh mất mát* nào xảy ra. Với mỗi điểm nằm trong *vùng không an toàn* như $\mathbf{x}_1, \mathbf{x}_2$ hay $\mathbf{x}_3$, ta cần có $\xi_i > 0$, tức *mất mát* đã xảy ra. Đại lượng này nên tỉ lệ với khoảng cách từ điểm vi phạm tương ứng tới biên giới an toàn. Nhận thấy rằng nếu $y_i = \pm 1$ là *nhãn* của $\mathbf{x}_i$ trong *vùng không an toàn* thì $\xi_i$ có thể được định nghĩa là

$$\xi_i = |\mathbf{w}^T\mathbf{x}_i + b - y_i| \tag{27.1}$$

(ở đây, ta đã bỏ mẫu số $\|\mathbf{w}\|_2$ đi vì ta chỉ cần một đại lượng tỉ lệ thuận.) Nhắc lại bài toán tối ưu cho *hard-margin SVM*:

$$
\begin{aligned}
(\mathbf{w}, b) &= \arg\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|_2^2 \\
\text{thoả mãn:} &\quad y_n(\mathbf{w}^T\mathbf{x}_n + b) \ge 1, \quad \forall n = 1, 2, \dots, N
\end{aligned}
\tag{27.2}
$$

Với *soft-margin SVM*, hàm mục tiêu sẽ có thêm một số hạng nữa giúp tối thiểu *tổng sự hy sinh*. Từ đó ta có hàm mục tiêu

$$\frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{n=1}^{N}\xi_n \tag{27.3}$$

trong đó $C$ là một hằng số dương. Điều kiện ràng buộc được thay đổi một chút. Với mỗi cặp dữ liệu $(\mathbf{x}_n, y_n)$, thay vì ràng buộc *cứng* $y_n(\mathbf{w}^T\mathbf{x}_n + b) \ge 1$, ta sử dụng ràng buộc *mềm*:

$$y_n(\mathbf{w}^T\mathbf{x}_n + b) \ge 1 - \xi_n \Leftrightarrow 1 - \xi_n - y_n(\mathbf{w}^T\mathbf{x}_n + b) \le 0, \quad \forall n = 1, 2, \dots, N$$

Và ràng buộc phụ $\xi_n \ge 0, \forall n = 1, 2, \dots, N$.

Tóm lại, ta sẽ có bài toán tối ưu *primal* cho *soft-margin SVM* như sau đây.

$$
\begin{aligned}
(\mathbf{w}, b, \xi) &= \arg\min_{\mathbf{w}, b, \xi} \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{n=1}^{N}\xi_n \\
\text{thoả mãn:} &\quad 1 - \xi_n - y_n(\mathbf{w}^T\mathbf{x}_n + b) \le 0, \quad \forall n = 1, 2, \dots, N \\
&\quad -\xi_n \le 0, \quad \forall n = 1, 2, \dots, N
\end{aligned}
\tag{27.4}
$$

**Nhận xét:**

- Nếu $C$ nhỏ, việc *sự hy sinh* cao hay thấp không gây ảnh hưởng nhiều tới giá trị của hàm mục tiêu, thuật toán sẽ điều chỉnh sao cho $\|\mathbf{w}\|_2^2$ là nhỏ nhất, tức *margin* là lớn nhất, điều này sẽ dẫn tới $\sum_{n=1}^{N} \xi_n$ sẽ lớn theo vì vùng an toàn bị nhỏ đi. Ngược lại, nếu $C$ quá lớn, để hàm mục tiêu đạt giá trị nhỏ nhất, thuật toán sẽ tập trung vào làm giảm $\sum_{n=1}^{N} \xi_n$. Trong trường hợp $C$ rất rất lớn và hai lớp là *linearly separable*, ta sẽ thu được $\sum_{n=1}^{N} \xi_n = 0$. Chú ý rằng giá trị này không thể nhỏ hơn $0$. Điều này đồng nghĩa với việc không có điểm nào phải *hy sinh*, tức ta thu được nghiệm cho *hard-margin SVM*. Nói cách khác, *hard-margin SVM* chính là một trường hợp đặc biệt của *soft-margin SVM*.
- Bài toán tối ưu (27.4) có thêm sự xuất hiện của các biến *slack* $\xi_n$. Các $\xi_n = 0$ tương ứng với những điểm dữ liệu nằm trong *vùng an toàn*. Các $0 < \xi_n \le 1$ tương ứng với những điểm nằm trong *vùng không an toàn* nhưng vẫn được phân loại đúng, tức vẫn nằm về đúng phía so với đường phân chia. Các $\xi_n > 1$ tương ứng với các điểm bị phân lớp sai.
- Hàm mục tiêu trong bài toán tối ưu (27.4) là một hàm lồi vì nó là tổng của hai hàm lồi: hàm norm và hàm tuyến tính. Các hàm ràng buộc cũng là các hàm tuyến tính theo $(\mathbf{w}, b, \xi)$. Vì vậy bài toán tối ưu (27.4) là một bài toán lồi, hơn nữa nó có thể biểu diễn dưới dạng một quadratic programming (QP).

Dưới đây, chúng ta sẽ cùng giải quyết bài toán tối ưu (27.4) bằng hai cách khác nhau.

## 27.3 Bài toán đối ngẫu Lagrange {#bai-toan-doi-ngau-lagrange}

Chú ý rằng bài toán này có thể giải trực tiếp bằng các toolbox hỗ trợ QP, nhưng giống như với *hard-margin SVM*, chúng ta sẽ quan tâm hơn tới bài toán đối ngẫu của nó.

Trước hết, ta cần kiểm tra tiêu chuẩn Slater cho bài toán tối ưu lồi (27.4). Nếu tiêu chuẩn này được thoả mãn, *strong duality* sẽ thoả mãn, và ta sẽ có nghiệm của bài toán tối ưu (27.4) là nghiệm của hệ điều kiện KKT (xem Chương 25).

### 27.3.1 Kiểm tra tiêu chuẩn Slater

Rõ ràng là với mọi $n = 1, 2, \dots, N$ và mọi $(\mathbf{w}, b)$, ta luôn có thể tìm được các số **dương** $\xi_n, n = 1, 2, \dots, N$, đủ lớn sao cho $y_n(\mathbf{w}^T\mathbf{x}_n + b) + \xi_n > 1, \forall n = 1, 2, \dots, N$. Vì vậy, bài toán này thoả mãn tiêu chuẩn Slater.

### 27.3.2 Lagrangian của bài toán Soft-margin SVM

Lagrangian cho bài toán (27.4) là

$$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\xi}, \boldsymbol{\lambda}, \boldsymbol{\mu}) = \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{n=1}^{N}\xi_n + \sum_{n=1}^{N}\lambda_n(1 - \xi_n - y_n(\mathbf{w}^T\mathbf{x}_n + b)) - \sum_{n=1}^{N}\mu_n\xi_n \tag{27.5}$$

với $\boldsymbol{\lambda} = [\lambda_1, \lambda_2, \dots, \lambda_N]^T \succeq 0$ và $\boldsymbol{\mu} = [\mu_1, \mu_2, \dots, \mu_N]^T \succeq 0$ là các biến đối ngẫu Lagrange.

### 27.3.3 Bài toán đối ngẫu

Hàm số đối ngẫu của bài toán tối ưu (27.4) là:

$$g(\boldsymbol{\lambda}, \boldsymbol{\mu}) = \min_{\mathbf{w}, b, \boldsymbol{\xi}} \mathcal{L}(\mathbf{w}, b, \boldsymbol{\xi}, \boldsymbol{\lambda}, \boldsymbol{\mu})$$

Với mỗi cặp $(\boldsymbol{\lambda}, \boldsymbol{\mu})$, chúng ta sẽ quan tâm tới $(\mathbf{w}, b, \boldsymbol{\xi})$ thoả mãn điều kiện đạo hàm của Lagrangian bằng 0:

$$\nabla_{\mathbf{w}}\mathcal{L} = 0 \Leftrightarrow \mathbf{w} = \sum_{n=1}^{N}\lambda_n y_n \mathbf{x}_n \tag{27.6}$$

$$\nabla_b\mathcal{L} = 0 \Leftrightarrow \sum_{n=1}^{N}\lambda_n y_n = 0 \tag{27.7}$$

$$\nabla_{\xi_n}\mathcal{L} = 0 \Leftrightarrow \lambda_n = C - \mu_n \tag{27.8}$$

Từ (27.8) ta thấy rằng ta chỉ quan tâm tới những cặp $(\boldsymbol{\lambda}, \boldsymbol{\mu})$ sao cho $\lambda_n = C - \mu_n$. Từ đây ta cũng suy ra $0 \le \lambda_n, \mu_n \le C, n = 1, 2, \dots, N$. Thay các biểu thức này vào biểu thức Lagrangian (27.5), ta thu được hàm mục tiêu của bài toán đối ngẫu[^1]

$$g(\boldsymbol{\lambda}, \boldsymbol{\mu}) = \sum_{n=1}^{N}\lambda_n - \frac{1}{2}\sum_{n=1}^{N}\sum_{m=1}^{N}\lambda_n\lambda_m y_n y_m \mathbf{x}_n^T\mathbf{x}_m \tag{27.9}$$

Chú ý rằng hàm này không phụ thuộc vào $\boldsymbol{\mu}$ nhưng ta cần lưu ý ràng buộc (27.8), ràng buộc này và điều kiện không âm của $\boldsymbol{\lambda}$ có thể được viết gọn lại thành $0 \le \lambda_n \le C$, khi đó ta đã giảm được biến $\boldsymbol{\mu}$. Lúc này, bài toán đối ngẫu trở thành

$$\boldsymbol{\lambda} = \arg\max_{\boldsymbol{\lambda}} g(\boldsymbol{\lambda})$$

thoả mãn:

$$\sum_{n=1}^{N}\lambda_n y_n = 0 \tag{27.10}$$

$$0 \le \lambda_n \le C, \quad \forall n = 1, 2, \dots, N \tag{27.11}$$

Bài toán này gần giống với bài toán đối ngẫu của *hard-margin SVM*, chỉ khác là có thêm ràng buộc mỗi $\lambda_n$ bị chặn trên bởi $C$. Khi $C$ rất lớn, ta có thể coi hai bài toán là như nhau.

Ràng buộc (27.11) còn được gọi là *box constraint* vì không gian các điểm $\boldsymbol{\lambda}$ thoả mãn ràng buộc này giống như một hình hộp chữ nhật trong không gian nhiều chiều. Bài toán này cũng hoàn toàn giải được bằng các công cụ giải QP thông thường, ví dụ CVXOPT như tôi đã thực hiện trong bài *hard-margin SVM*. Sau khi tìm được $\lambda$ của bài toán đối ngẫu, ta vẫn phải quay lại tìm nghiệm $(\mathbf{w}, b, \boldsymbol{\xi})$ của bài toán gốc. Trước hết, chúng ta cùng xem xét hệ điều kiện KKT và các tính chất của nghiệm.

### 27.3.4 Hệ điều kiện KKT

*(Bạn đọc không muốn đi sâu vào toán có thể bỏ qua mục này)*

Hệ điều kiện KKT[^2] của bài toán tối ưu *soft-margin SVM* là, với mọi $n = 1, 2, \dots, N$:

$$1 - \xi_n - y_n(\mathbf{w}^T\mathbf{x}_n + b) \le 0 \tag{27.12}$$

$$-\xi_n \le 0 \tag{27.13}$$

$$\lambda_n \ge 0 \tag{27.14}$$

$$\mu_n \ge 0 \tag{27.15}$$

$$\lambda_n(1 - \xi_n - y_n(\mathbf{w}^T\mathbf{x}_n + b)) = 0 \tag{27.16}$$

$$\mu_n\xi_n = 0 \tag{27.17}$$

$$\mathbf{w} = \sum_{n=1}^{N}\lambda_n y_n \mathbf{x}_n \tag{27.6}$$

$$\sum_{n=1}^{N}\lambda_n y_n = 0 \tag{27.7}$$

$$\lambda_n = C - \mu_n \tag{27.8}$$

Từ (27.8) ta thấy chỉ có những $n$ ứng với $\lambda_n > 0$ mới đóng góp vào nghiệm $\mathbf{w}$ của bài toán. Tập hợp $\mathcal{S} = \{n : \lambda_n > 0\}$ được gọi là *support set*, và $\{\mathbf{x}_n, n \in \mathcal{S}\}$ được gọi là tập các điểm *support vectors*.

Khi $\lambda_n > 0$, (27.16) chỉ ra rằng

$$y_n(\mathbf{w}^T\mathbf{x}_n + b) = 1 - \xi_n \tag{27.18}$$

Nếu có thêm điều kiện $0 < \lambda_n < C$, (27.11) nói rằng $\mu_n = C - \lambda_n > 0$, kết hợp với (27.17), ta thu được $\xi_n = 0$. Tiếp tục kết hợp với (27.18), ta suy ra $y_n(\mathbf{w}^T\mathbf{x}_n + b) = 1$. Nói cách khác,

$$\mathbf{w}^T\mathbf{x}_n + b = y_n, \quad \forall n : 0 < \lambda_n < C \tag{27.19}$$

Tóm lại, khi $0 < \lambda_n < C$, các điểm $\mathbf{x}_n$ nằm *chính xác* trên các *margin* (hai đường nét đứt mảnh trong <FigRef figs="27.2">Hình 27.2</FigRef>). Tương tự như với *hard-margin SVM*, giá trị $b$ có thể được tính theo công thức (*numerical stable solution*):

$$b = \frac{1}{N_{\mathcal{M}}}\sum_{m \in \mathcal{M}}\left(y_m - \mathbf{w}^T\mathbf{x}_m\right) \tag{27.20}$$

với $\mathcal{M} = \{m : 0 < \lambda_m < C\}$ và $N_{\mathcal{M}}$ là số phần tử của $\mathcal{S}$. Nghiệm của bài toán *soft-margin SVM* được cho bởi (27.8) và (27.20).

<CalloutBox type="note" title="Nghiệm của bài toán soft-margin SVM">

$$\mathbf{w} = \sum_{m \in \mathcal{S}}\lambda_m y_m \mathbf{x}_m \tag{27.21}$$

$$b = \frac{1}{N_{\mathcal{M}}}\sum_{n \in \mathcal{M}}(y_n - \mathbf{w}^T\mathbf{x}_n) = \frac{1}{N_{\mathcal{M}}}\sum_{n \in \mathcal{M}}\left(y_n - \sum_{m \in \mathcal{S}}\lambda_m y_m \mathbf{x}_m^T\mathbf{x}_n\right) \tag{27.22}$$

</CalloutBox>

Cũng từ (27.18) và (27.16) ta suy ra $y_n(\mathbf{w}^T\mathbf{x}_n + b) \le 1$ với những điểm tương ứng với $\lambda_n = C$. Tức những điểm này nằm giữa hoặc trên hai đường *margin*. Như vậy, dựa trên các giá trị của $\lambda_n$ ta có thể dự đoán được vị trí tương đối của $\mathbf{x}_n$ so với hai đường *margin*.

Mục đích cuối cùng là xác định nhãn cho một điểm mới hơn là tính cụ thể $\mathbf{w}$ và $b$. Vì vậy, ta quan tâm hơn tới cách xác định giá trị của biểu thức sau đây với $\mathbf{x}$ bất kỳ:

$$\mathbf{w}^T\mathbf{x} + b = \sum_{m \in \mathcal{S}}\lambda_m y_m \mathbf{x}_m^T\mathbf{x} + \frac{1}{N_{\mathcal{M}}}\sum_{n \in \mathcal{M}}\left(y_n - \sum_{m \in \mathcal{S}}\lambda_m y_m \mathbf{x}_m^T\mathbf{x}_n\right) \tag{27.23}$$

Trong cách tính này, nếu biết cách tính các tích vô hướng $\mathbf{x}_m^T\mathbf{x}$ và $\mathbf{x}_m^T\mathbf{x}_n$, ta có thể xác định được bộ phân lớp. Trong chương tiếp theo, ta sẽ thấy rằng bằng cách sử dụng các *phép biến đổi phi tuyến (nonlinear transformation)* để thay đổi tích vô hướng bằng các hàm khác, ta sẽ thu được các bộ phân lớp làm việc hiệu quả với dữ liệu không *linear separable*.

## 27.4 Bài toán tối ưu không ràng buộc cho soft-margin SVM {#bai-toan-toi-uu-khong-rang-buoc}

Trong mục này, chúng ta sẽ đưa bài toán tối ưu có ràng buộc (27.4) về một bài toán tối ưu không ràng buộc, và có khả năng giải được bằng các phương pháp gradient descent giống như các neural network. Đây cũng là nền tảng để kết hợp một *multi-class SVM* vào các neural network, như sẽ được trình bày trong Chương 29.

### 27.4.1 Bài toán tối ưu không ràng buộc tương đương

Để ý thấy rằng điều kiện ràng buộc thứ nhất:

$$1 - \xi_n - y_n(\mathbf{w}^T\mathbf{x}_n + b) \le 0 \Leftrightarrow \xi_n \ge 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) \tag{27.24}$$

Kết hợp với điều kiện $\xi_n \ge 0$ ta sẽ thu được bài toán ràng buộc tương đương với bài toán (27.4) như sau:

$$
\begin{aligned}
(\mathbf{w}, b, \xi) &= \arg\min_{\mathbf{w}, b, \xi} \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{n=1}^{N}\xi_n \\
\text{thoả mãn:} &\quad \xi_n \ge \max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)), \quad \forall n = 1, 2, \dots, N
\end{aligned}
\tag{27.25}
$$

Tiếp theo, để đưa bài toán (27.25) về dạng không ràng buộc, chúng ta sẽ chứng minh nhận xét sau đây bằng phương pháp phản chứng. Nếu $(\mathbf{w}, b, \xi)$ là nghiệm của bài toán tối ưu (27.25), tức tại đó hàm mục tiêu đạt giá trị nhỏ nhất, thì

$$\xi_n = \max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)), \quad \forall n = 1, 2, \dots, N \tag{27.26}$$

Thật vậy, giả sử ngược lại, tồn tại $n$ sao cho

$$\xi_n > \max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)),$$

chọn $\xi_n' = \max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b))$, ta sẽ thu được một giá trị thấp hơn của hàm mục tiêu, trong khi tất cả các ràng buộc vẫn được thoả mãn. Điều này mâu thuẫn với việc hàm mục tiêu đã đạt giá trị nhỏ nhất! Điều mâu thuẫn này chỉ ra rằng nhận xét (27.26) là chính xác.

Khi đó, bằng cách thay toàn bộ các giá trị của $\xi_n$ trong (27.26) vào hàm mục tiêu, ta thu được bài toán tối ưu

$$
\begin{aligned}
(\mathbf{w}, b, \xi) &= \arg\min_{\mathbf{w}, b, \xi} \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{n=1}^{N}\max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)) \\
\text{thoả mãn:} &\quad \xi_n = \max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)), \quad \forall n = 1, 2, \dots, N
\end{aligned}
\tag{27.27}
$$

Từ đây ta thấy rằng biến số $\xi$ không còn quan trọng trong bài toán này nữa, ta có thể lược bỏ ràng buộc này mà không làm thay đổi nghiệm của bài toán.

Bài toán (27.27) tương đương với

$$(\mathbf{w}, b) = \arg\min_{\mathbf{w}, b}\left\{\frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{n=1}^{N}\max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)) \triangleq J(\mathbf{w}, b)\right\} \tag{27.28}$$

Đây là một bài toán tối ưu không ràng buộc với hàm mất mát $J(\mathbf{w}, b)$. Bài toán này có thể giải được bằng các phương pháp gradient descent. Nhưng trước hết, chúng ta cùng xem xét hàm mất mát này từ một góc nhìn khác. Góc nhìn mới này giúp xây dựng hàm mất mát $J(\mathbf{w}, b)$ một cách *tự nhiên* hơn bằng cách sử dụng một hàm số có tên là *hinge loss*.

### 27.4.2 Hinge loss

Nhắc lại một chút về hàm *cross entropy*. Với mỗi cặp hệ số $(\mathbf{w}, b)$ và cặp dữ liệu $(\mathbf{x}_n, y_n)$, đặt $z_n = \mathbf{w}^T\mathbf{x}_n + b$ và $a_n = \sigma(z_n)$ ($\sigma$ là *sigmoid function*). Hàm *cross entropy* được định nghĩa là

$$J_n^1(\mathbf{w}, b) = -(y_n\log(a_n) + (1 - y_n)\log(1 - a_n)) \tag{27.29}$$

Hàm *cross entropy* đạt giá trị càng nhỏ nếu xác suất $a_n$ càng gần với $y_n$ ($0 < a_n < 1$).

Ở đây, chúng ta làm quen với một hàm số khác cũng được sử dụng nhiều trong các bộ phân lớp. Hàm số này có dạng

$$J_n(\mathbf{w}, b) = \max(0, 1 - y_n z_n)$$

<figure id="fig-27-3">
  <img src="/figures/ch27/fig-27-3.jpg" alt="Hình 27.3 Hinge loss và zero-one loss">
  <figcaption><strong>Hình 27.3:</strong> Hinge loss (màu xanh) và zero-one loss (màu đen). Với zero-one loss, những điểm nằm xa margin (hoành độ bằng 1) và boundary (hoành độ bằng 0) được <em>đối xử</em> như nhau. Trong khi đó, với hinge loss, những điểm ở xa về phía trái gây ra mất mát nhiều hơn.</figcaption>
</figure>

Hàm này có tên là *hinge loss*. Trong đó, $z_n = \mathbf{w}^T\mathbf{x}_n + b$ có thể được coi là *score* của $\mathbf{x}_n$ ứng với cặp hệ số $(\mathbf{w}, b)$, $y_n$ chính là đầu ra mong muốn. Chúng ta sẽ sớm thấy ý nghĩa của hàm này thông qua đồ thị của hàm tương ứng. <FigRef figs="27.3">Hình 27.3</FigRef> mô tả đồ thị hàm số *hinge loss*[^3] $f(yz) = \max(0, 1 - yz)$ và so sánh với hàm *zero-one loss*. Hàm *zero-one loss* là hàm *đếm số điểm bị phân lớp lỗi*. Trong <FigRef figs="27.3">Hình 27.3</FigRef>, biến số là $yz$ là tích của đầu ra mong muốn (ground truth) và *score* $z$. Những điểm ở phía phải của trục tung ứng với những điểm được phân loại đúng, tức $z$ tìm được cùng dấu với $y$. Những điểm ở phía trái của trục tung ứng với các điểm bị phân loại sai. Ta có các nhận xét sau đây:

- Với hàm *zero-one loss*, các điểm có *score* ngược dấu với đầu ra mong muốn ($yz < 0$) sẽ gây ra mất mát như nhau (bằng 1), bất kể chúng ở gần hay xa đường ranh giới (trục tung). Đây là một hàm rời rạc, rất khó tối ưu và ta cũng khó có thể đo đếm được *sự hy sinh* như đã định nghĩa ở phần đầu.
- Với hàm *hinge loss*, những điểm nằm trong vùng an toàn, ứng với $yz \ge 1$, sẽ không gây ra mất mát gì. Những điểm nằm giữa margin của lớp tương ứng và đường ranh giới ứng với $0 < yz < 1$. Những điểm này gây ra một mất mát nhỏ (nhỏ hơn 1). Những điểm bị *misclassified*, tức $yz < 0$ sẽ gây ra mất mát lớn hơn. Vì vậy, khi tối thiểu hàm mất mát, ta sẽ hạn chế được những điểm bị *misclassified* và *lấn* sang phần *lãnh thổ* của lớp còn lại quá nhiều. Đây chính là một ưu điểm của hàm *hinge loss*.
- Hàm *hinge loss* là một hàm liên tục, và *có đạo hàm tại gần như mọi nơi (almost everywhere differentiable)* trừ điểm có hoành độ bằng 1. Ngoài ra, đạo hàm của hàm này cũng rất dễ xác định: bằng -1 tại các điểm nhỏ hơn 1 và bằng 0 tại các điểm lớn hơn 1. Tại 1, ta có thể coi như đạo hàm của nó bằng 0 giống như cách tính đạo hàm của hàm ReLU.

### 27.4.3 Xây dựng hàm mất mát

Xét bài toán *soft-margin SVM* bằng cách sử dụng *hinge loss*, với mỗi cặp $(\mathbf{w}, b)$, đặt

$$L_n(\mathbf{w}, b) = \max(0, 1 - y_n z_n) = \max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)) \tag{27.30}$$

Lấy trung bình cộng của các *loss* này theo mọi điểm dữ liệu trong tập huấn luyện ta được

$$L(\mathbf{w}, b) = \frac{1}{N}\sum_{n=1}^{N} L_n = \frac{1}{N}\sum_{n=1}^{N}\max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b))$$

*Câu hỏi đặt ra là, nếu ta trực tiếp tối ưu trung bình các hinge loss này thì điều gì sẽ xảy ra?*

Trong trường hợp dữ liệu của hai lớp là *linearly separable*, ta sẽ có giá trị tối ưu tìm được của $L(\mathbf{w}, b)$ sẽ bằng 0. Điều này có nghĩa là:

$$1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) \le 0, \quad \forall n = 1, 2, \dots, N \tag{27.31}$$

Nhân cả hai vế với một hằng số $a > 1$ ta có:

$$a - y_n(a\mathbf{w}^T\mathbf{x}_n + ab) \le 0, \quad \forall n = 1, 2, \dots, N \tag{27.32}$$

$$\Rightarrow 1 - y_n(a\mathbf{w}^T\mathbf{x}_n + ab) \le 1 - a < 0, \quad \forall n = 1, 2, \dots, N \tag{27.33}$$

Điều này nghĩa là $(a\mathbf{w}, ab)$ cũng là nghiệm của bài toán. Nếu không có điều kiện gì thêm, bài toán có thể dẫn tới nghiệm không ổn định vì các hệ số của nghiệm có thể lớn tuỳ ý!

Để tránh *bug* này, chúng ta cần thêm một số hạng nữa vào $L(\mathbf{w}, b)$ gọi là số hạng *regularization*, giống như cách chúng ta đã làm để tránh *overfitting* trong neural networks. Lúc này, ta sẽ có hàm mất mát tổng cộng là

$$J(\mathbf{w}, b) = L(\mathbf{w}, b) + \lambda R(\mathbf{w}, b)$$

với $\lambda$ là một số dương, gọi là *regularization parameter*, hàm $R()$ sẽ giúp hạn chế việc các hệ số $(\mathbf{w}, b)$ trở nên quá lớn. Có nhiều cách chọn hàm $R()$, nhưng cách phổ biến nhất là $l_2$, khi đó hàm mất mát của *soft-margin SVM* trở thành

$$J(\mathbf{w}, b) = \frac{1}{N}\left(\underbrace{\sum_{n=1}^{N}\max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b))}_{\text{hinge loss}} + \underbrace{\frac{\lambda}{2}\|\mathbf{w}\|_2^2}_{\text{regularization}}\right) \tag{27.34}$$

Kỹ thuật này còn gọi là *weight decay*. **Chú ý rằng weight decay thường không được áp dụng lên thành phần bias $b$.**

Ta thấy rằng hàm mất mát (27.34) giống với hàm mất mát (27.28) với $\lambda = \frac{1}{C}$, và thay việc lấy trung bình cộng bằng việc tính tổng.

Trong phần tiếp theo của mục này, chúng ta sẽ quan tâm tới bài toán tối ưu hàm mất mát được cho trong (27.34). Trước hết, đây là một hàm lồi theo $\mathbf{w}, b$ vì các lý do sau:

- $1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)$ là một hàm tuyến tính theo $\mathbf{w}, b$ nên nó là một hàm lồi. Hàm lấy giá trị lớn hơn trong hai hàm lồi là một hàm lồi, vì vậy, *hinge loss* là một hàm lồi.
- Hàm norm cũng là một hàm lồi.
- Tổng của hai hàm lồi là một hàm lồi.

Vì hàm mất mát là lồi, các thuật toán gradient descent với *learning rate* phù hợp sẽ giúp tìm được nghiệm của bài toán.

### 27.4.4 Tối ưu hàm mất mát

Vì việc tối ưu hàm mất mát dựa trên gradient descent, việc chính của mục này là tính đạo hàm của hàm mất mát theo $\mathbf{w}$ và $b$.

Đạo hàm của phần *hinge loss* không quá phức tạp:

$$\nabla_{\mathbf{w}}\left(\max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b))\right) = \begin{cases} -y_n\mathbf{x}_n & \text{nếu } 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) \ge 0 \\ \mathbf{0} & \text{o.w.} \end{cases} \tag{27.35}$$

$$\nabla_{b}\left(\max(0, 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b))\right) = \begin{cases} -y_n & \text{nếu } 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) \ge 0 \\ 0 & \text{o.w.} \end{cases} \tag{27.36}$$

Phần *regularization* cũng có đạo hàm tương đối đơn giản:

$$\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda\mathbf{w}; \quad \nabla_{b}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = 0 \tag{27.37}$$

Nếu cập nhật bằng gradient descent thông qua chỉ một điểm dữ liệu $(\mathbf{x}_n, y_n)$ (*stochastic gradient descent*). Nếu $1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) < 0$, ta không cập nhật gì và chuyển sang điểm tiếp theo. Ngược lại biểu thức cập nhật cho $\mathbf{w}, b$ được cho bởi

$$\mathbf{w} \leftarrow \mathbf{w} - \eta(-y_n\mathbf{x}_n + \lambda\mathbf{w}); \quad b \leftarrow b + \eta y_n \quad \text{nếu } 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) \ge 0 \tag{27.38}$$

$$\mathbf{w} \leftarrow \mathbf{w} - \eta\lambda\mathbf{w}; \quad b \leftarrow b \quad \text{o.w.} \tag{27.39}$$

với $\eta$ là *learning rate*. Với *mini-batch gradient descent* hoặc *batch gradient descent*, các biểu thức đạo hàm trên đây hoàn toàn có thể được lập trình bằng các kỹ thuật *vectorization*, như chúng ta sẽ thấy trong mục tiếp theo.

## 27.5 Lập trình với soft-margin SVM {#lap-trinh-voi-soft-margin-svm}

Trong mục này, chúng ta sẽ đi tìm nghiệm của một bài toán *soft-margin SVM* bằng ba cách khác nhau: sử dụng thư viện sklearn, giải bài toán đối ngẫu bằng CVXOPT, và tối ưu hàm mất mát không ràng buộc bằng phương pháp gradient descent. Giá trị $C$ được sử dụng là 100. Nếu mọi tính toán ở trên là chính xác, nghiệm của ba cách làm này sẽ gần giống nhau, khác nhau có thể một chút bởi sai số trong tính toán[^4]. Chúng ta cũng sẽ thay $C$ bởi những giá trị khác nhau và cùng xem các *margin* thay đổi như thế nào.

#### Khai báo thư viện và tạo dữ liệu giả

```python
from __future__ import print_function
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(22)

means = [[2, 2], [4, 2]]
cov = [[.7, 0], [0, .7]]
N = 20 # number of samplers per class
X0 = np.random.multivariate_normal(means[0], cov, N) # each row is a data point
X1 = np.random.multivariate_normal(means[1], cov, N)
X = np.concatenate((X0, X1))
y = np.concatenate((np.ones(N), -np.ones(N)))
```

Các điểm màu xanh và đỏ trên <FigRef figs="27.4">Hình 27.4</FigRef> minh hoạ các điểm dữ liệu của hai lớp. Dữ liệu này là *gần linearly separable*.

### 27.5.1 Giải bài toán bằng thư viện sklearn

```python
from sklearn.svm import SVC
C = 100
clf = SVC(kernel = 'linear', C = C)
clf.fit(X, y)
w_sklearn = clf.coef_.reshape(-1, 1)
b_sklearn = clf.intercept_[0]
print(w_sklearn.T, b_sklearn)
```

*Kết quả:*

```text
w_sklearn =  [[-1.87461946 -1.80697358]]
b_sklearn =  8.49691190196
```

### 27.5.2 Tìm nghiệm bằng cách giải bài toán đối ngẫu

Đoạn code dưới đây tương tự như việc giải bài toán *hard-margin SVM*, chỉ khác rằng ta có thêm ràng buộc về chặn trên của các nhân tử Lagrange:

```python
from cvxopt import matrix, solvers
# build K
V = np.concatenate((X0, -X1), axis = 0) # V[n,:] = y[n]*X[n]
K = matrix(V.dot(V.T))
p = matrix(-np.ones((2*N, 1)))
# build A, b, G, h
G = matrix(np.vstack((-np.eye(2*N), np.eye(2*N))))
h = np.vstack((np.zeros((2*N, 1)), C*np.ones((2*N, 1))))
h = matrix(np.vstack((np.zeros((2*N, 1)), C*np.ones((2*N, 1)))))
A = matrix(y.reshape((-1, 2*N)))
b = matrix(np.zeros((1, 1)))
solvers.options['show_progress'] = False
sol = solvers.qp(K, p, G, h, A, b)

l = np.array(sol['x']).reshape(2*N) # lambda vector

# support set
S = np.where(l > 1e-5)[0]
S2 = np.where(l < .999*C)[0]
# margin set
M = [val for val in S if val in S2] # intersection of two lists

VS = V[S]           # shape (NS, d)
lS = l[S]           # shape (NS,)
w_dual = lS.dot(VS) # shape (d,)
yM = y[M]           # shape(NM,)
XM = X[M]           # shape(NM, d)
b_dual = np.mean(yM - XM.dot(w_dual)) # shape (1,)
print('w_dual = ', w_dual)
print('b_dual = ', b_dual)
```

*Kết quả:*

```text
w_dual =  [-1.87457279 -1.80695039]
b_dual =  8.49672109814
```

Kết quả này gần giống với kết quả tìm được bằng sklearn.

### 27.5.3 Tìm nghiệm bằng giải bài toán tối ưu không ràng buộc

Trong phương pháp này, chúng ta cần tính gradient của hàm mất mát. Như thường lệ, chúng ta cần kiểm chứng này bằng cách so sánh với *numerical gradient*. Chú ý rằng trong phương pháp này, ta cần dùng tham số `lam = 1/C`. Trước hết ta viết các hàm tính giá trị hàm mất mát và đạo hàm theo $\mathbf{w}$ và $b$.

```python
lam = 1./C
def loss(X, y, w, b):
    """
    X.shape = (2N, d), y.shape = (2N,), w.shape = (d,), b is a scalar
    """
    z = X.dot(w) + b # shape (2N,)
    yz = y*z
    return (np.sum(np.maximum(0, 1 - yz)) + .5*lam*w.dot(w))/X.shape[0]

def grad(X, y, w, b):
    z = X.dot(w) + b # shape (2N,)
    yz = y*z         # element wise product, shape (2N,)
    active_set = np.where(yz <= 1)[0] # consider 1 - yz >= 0 only
    _yX = - X*y[:, np.newaxis]   # each row is y_n*x_n
    grad_w = (np.sum(_yX[active_set], axis = 0) + lam*w)/X.shape[0]
    grad_b = (-np.sum(y[active_set]))/X.shape[0]
    return (grad_w, grad_b)

def num_grad(X, y, w, b):
    eps = 1e-10
    gw = np.zeros_like(w)
    gb = 0
    for i in xrange(len(w)):
        wp = w.copy()
        wm = w.copy()
        wp[i] += eps
        wm[i] -= eps
        gw[i] = (loss(X, y, wp, b) - loss(X, y, wm, b))/(2*eps)
    gb = (loss(X, y, w, b + eps) - loss(X, y, w, b - eps))/(2*eps)
    return (gw, gb)

w = .1*np.random.randn(X.shape[1])
b = np.random.randn()
(gw0, gb0) = grad(X, y, w, b)
(gw1, gb1) = num_grad(X, y, w, b)
print('grad_w difference = ', np.linalg.norm(gw0 - gw1))
print('grad_b difference = ', np.linalg.norm(gb0 - gb1))
```

*Kết quả:*

```text
grad_w difference =  1.27702840067e-06
grad_b difference =  4.13701854995e-08
```

Sự sai khác giữa hai cách tính là nhỏ; vậy ta có thể tin tưởng sử dụng hàm `grad` trong gradient descent.

```python
def softmarginSVM_gd(X, y, w0, b0, eta):
    w = w0
    b = b0
    it = 0
    while it < 10000:
        it = it + 1
        (gw, gb) = grad(X, y, w, b)
        w -= eta*gw
        b -= eta*gb
        if (it % 1000) == 0:
            print('iter %d' %it + ' loss: %f' %loss(X, y, w, b))
    return (w, b)

w0 = .1*np.random.randn(X.shape[1])
b0 = .1*np.random.randn()
lr = 0.05
(w_hinge, b_hinge) = softmarginSVM_gd(X, y, w0, b0, lr)
print('w_hinge = ', w_dual)
print('b_hinge = ', b_dual)
```

*Kết quả:*

```text
iter 1000 loss: 0.436460
iter 2000 loss: 0.405307
iter 3000 loss: 0.399860
iter 4000 loss: 0.395440
iter 5000 loss: 0.394562
iter 6000 loss: 0.393958
iter 7000 loss: 0.393805
iter 8000 loss: 0.393942
iter 9000 loss: 0.394005
iter 10000 loss: 0.393758
w_hinge =  [-1.87457279 -1.80695039]
b_hinge =  8.49672109814
```

Ta thấy rằng `loss` giảm dần và hội tụ theo thời gian, chứng tỏ *learning rate* là phù hợp. Nghiệm tìm được cũng gần giống nghiệm của hai cách làm phía trên.

<FigRef figs="27.4">Hình 27.4</FigRef> minh hoạ các nghiệm tìm được bằng ba phương pháp phía trên. Ta thấy rằng các nghiệm tìm được gần như giống nhau.

<figure id="fig-27-4">
  <img src="/figures/ch27/fig-27-4.jpg" alt="Hình 27.4 Các đường phân chia tìm được bởi ba cách khác nhau">
  <figcaption><strong>Hình 27.4:</strong> Các đường phân chia tìm được bởi ba cách khác nhau: a) Thư viện sklearn, b) Giải bài toán đối ngẫu bằng CVXOPT, c) Hàm hinge loss. Các kết quả tìm được gần như giống nhau.</figcaption>
</figure>

### 27.5.4 Ảnh hưởng của $C$ lên nghiệm

<FigRef figs="27.5">Hình 27.5</FigRef> minh hoạ nghiệm tìm được bằng sklearn với các giá trị $C$ khác nhau. Quan sát thấy khi $C$ càng lớn, biên càng nhỏ đi. Điều này phù hợp với các suy luận ở đầu chương.

<figure id="fig-27-5">
  <img src="/figures/ch27/fig-27-5.jpg" alt="Hình 27.5 Ảnh hưởng của C lên nghiệm của soft-margin SVM">
  <figcaption><strong>Hình 27.5:</strong> Ảnh hưởng của <em>C</em> lên nghiệm của soft-margin SVM. <em>C</em> càng lớn, biên càng nhỏ, và ngược lại.</figcaption>
</figure>

## 27.6 Tóm tắt và thảo luận {#tom-tat-va-thao-luan}

- SVM thuần (*hard-margin SVM*) hoạt động không hiệu quả khi có nhiễu ở gần ranh giới hoặc thậm chí khi dữ liệu giữa hai lớp gần *linearly separable*. Soft-margin SVM có thể giúp khắc phục điểm này.
- Trong soft-margin SVM, chúng ta chấp nhận lỗi xảy ra ở một vài điểm dữ liệu. Lỗi này được xác định bằng khoảng cách từ điểm đó tới đường *margin* tương ứng. Bài toán tối ưu sẽ tối thiểu lỗi này bằng cách sử dụng thêm các biến được gọi là *slack variables*. Để giải bài toán tối ưu, có hai cách khác nhau.
- Cách thứ nhất là giải bài toán đối ngẫu. Bài toán đối ngẫu của soft margin SVM rất giống với bài toán đối ngẫu của hard-margin SVM, chỉ khác ở ràng buộc chặn trên của các nhân tử Lagrange. Ràng buộc này còn được gọi là *box constraint*.
- Cách thứ hai là đưa bài toán về dạng không ràng buộc dựa trên một hàm mới gọi là *hinge loss*. Với cách này, hàm mất mát thu được là một hàm lồi và có thể giải được một cách hiệu quả bằng các phương pháp gradient descent.
- Soft-margin SVM yêu cầu chọn hằng số $C$. Hướng tiếp cận này còn được gọi là C-SVM. Ngoài ra, còn có một hướng tiếp cận khác cũng hay được sử dụng, gọi là $\nu$-SVM [SSWB00].
- Source code cho chương này có thể được tìm thấy tại <https://goo.gl/PuWxba>.
- LIBSVM là một thư viện SVM phổ biến (<https://goo.gl/Dt7o7r>).
- **Đọc thêm:** L. Rosasco *et al.*, *Are Loss Functions All the Same?* (<https://goo.gl/QH2Cgr>). *Neural Computation*, 2004 [RDVC+04].

[^1]: Bạn đọc hãy coi đây như là một bài tập nhỏ.
[^2]: Để cho dễ hình dung, các điều kiện (27.6) (27.7) (27.8) đã được nhắc lại trong hệ này.
[^3]: Đồ thị của hàm số này có hình giống chiếc bản lề. Trong tiếng Anh, *hinge* nghĩa là bản lề.
[^4]: Ta có thể khẳng định việc này vì bài toán tối ưu *soft-margin SVM* là lồi.
