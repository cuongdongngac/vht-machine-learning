---
title: "Chương 26: Support vector machine"
description: "Chương 26: Support vector machine — ý tưởng maximum margin classifier, xây dựng bài toán tối ưu gốc, bài toán đối ngẫu Lagrange, điều kiện KKT, support vector và lập trình tìm nghiệm với CVXOPT và scikit-learn."
---

# Chương 26: Support vector machine

## 26.1 Giới thiệu {#gioi-thieu}

Support vector machine (SVM) là một trong những thuật toán phân lớp phổ biến và hiệu quả. Ý tưởng đứng sau SVM khá đơn giản, nhưng để hiểu được cách tìm nghiệm của nó, chúng ta cần một chút kiến thức về tối ưu và *duality*.

Trước khi đi vào phần ý tưởng chính của SVM, chúng ta cùng ôn lại kiến thức về hình học giải tích trong chương trình phổ thông.

### 26.1.1 Khoảng cách từ một điểm tới một siêu mặt phẳng

Trong không gian hai chiều, khoảng cách từ một điểm có toạ độ $(x_0, y_0)$ tới *đường thẳng* có phương trình $w_1 x + w_2 y + b = 0$ được xác định bởi

$$\frac{|w_1 x_0 + w_2 y_0 + b|}{\sqrt{w_1^2 + w_2^2}}$$

Trong không gian ba chiều, khoảng cách từ một điểm có toạ độ $(x_0, y_0, z_0)$ tới một *mặt phẳng* có phương trình $w_1 x + w_2 y + w_3 z + b = 0$ được xác định bởi

$$\frac{|w_1 x_0 + w_2 y_0 + w_3 z_0 + b|}{\sqrt{w_1^2 + w_2^2 + w_3^2}}$$

Hơn nữa, nếu bỏ dấu trị tuyệt đối ở tử số, ta có thể xác định được điểm đó nằm về phía nào của *đường thẳng* hay *mặt phẳng* đang xét. Những điểm làm cho biểu thức trong dấu giá trị tuyệt đối mang dấu dương nằm về cùng một phía (tạm gọi là *phía dương*), những điểm làm cho giá trị này mang dấu âm nằm về phía còn lại (gọi là *phía âm*). Những điểm nằm trên *đường thẳng/mặt phẳng* sẽ làm cho tử số có giá trị bằng 0, tức khoảng cách bằng 0.

Các công thức này có thể được tổng quát lên cho trường hợp không gian $d$ chiều. Khoảng cách từ một điểm (vector) có toạ độ $(x_{10}, x_{20}, \dots, x_{d0})$ tới *siêu mặt phẳng* (*hyperplane*) có phương trình $w_1 x_1 + w_2 x_2 + \cdots + w_d x_d + b = 0$ được xác định bởi

$$\frac{|w_1 x_{10} + w_2 x_{20} + \cdots + w_d x_{d0} + b|}{\sqrt{w_1^2 + w_2^2 + \cdots + w_d^2}} = \frac{|\mathbf{w}^T\mathbf{x}_0 + b|}{\|\mathbf{w}\|_2}$$

với $\mathbf{x}_0 = [x_{10}, x_{20}, \dots, x_{d0}]^T, \mathbf{w} = [w_1, w_2, \dots, w_d]^T$.

### 26.1.2 Nhắc lại bài toán phân chia hai lớp dữ liệu

Chúng ta cùng quay lại với bài toán phân lớp như đã đề cập trong Chương 13 – Perceptron Learning Algorithm (PLA). Giả sử rằng có hai lớp dữ liệu được mô tả bởi các điểm (feature vector) trong không gian nhiều chiều, hơn nữa, hai lớp dữ liệu này là *linearly separable*, tức tồn tại một siêu phẳng phân chia chính xác hai lớp đó. Hãy tìm một siêu phẳng phân chia hai lớp đó, tức tất cả các điểm thuộc một lớp nằm về cùng một phía của siêu phẳng đó và ngược phía với toàn bộ các điểm thuộc lớp còn lại. Chúng ta đã biết rằng, thuật toán PLA có thể làm được việc này nhưng nó có thể cho chúng ta vô số nghiệm như <FigRef figs="26.1">Hình 26.1</FigRef>.

<figure id="fig-26-1">
  <img src="/figures/ch26/fig-26-1.jpg" alt="Hình 26.1 Hai lớp dữ liệu đỏ và xanh là linearly separable">
  <figcaption><strong>Hình 26.1:</strong> Hai lớp dữ liệu đỏ và xanh là <em>linearly separable</em>. Có vô số các đường thẳng có thể phân tách chính xác hai lớp dữ liệu này (Xem thêm Chương 13–Perceptron learning algorithm).</figcaption>
</figure>

Có một câu hỏi được đặt ra ở đây. Trong vô số các mặt phân chia đó, đâu là mặt tốt nhất. Trong ba đường thẳng minh họa trong <FigRef figs="26.1">Hình 26.1</FigRef>, có hai đường thẳng khá *lệch* về phía lớp màu đỏ. Điều này có thể khiến cho lớp màu đỏ *không vui vì lãnh thổ bị lấn nhiều quá*. Việc này có thể khiến cho các điểm màu đỏ trong tương lai bị phân lớp lỗi thành điểm màu xanh. Liệu có cách nào để tìm được đường phân chia mà cả hai lớp đều cảm thấy *công bằng* và *hạnh phúc* nhất hay không?

Để trả lời câu hỏi này, chúng ta cần tìm một tiêu chuẩn để đo sự *hạnh phúc* của mỗi lớp. Nếu ta định nghĩa *mức độ hạnh phúc* của một lớp tỉ lệ thuận với *khoảng cách gần nhất* từ một điểm của lớp đó tới đường/mặt phân chia, ở <FigRef figs="26.2">Hình 26.2a</FigRef>, lớp màu đỏ sẽ *không được hạnh phúc cho lắm* vì đường phân chia gần nó hơn lớp màu xanh rất nhiều. Chúng ta cần một đường phân chia sao cho khoảng cách từ điểm gần nhất của mỗi lớp (các điểm được khoanh tròn) tới đường phân chia là như nhau, như thế thì mới *công bằng*. Khoảng cách như nhau này được gọi là *biên* hoặc *lề* (*margin*).

Đã có *công bằng* rồi, chúng ta cần *thịnh vượng* nữa. *Công bằng* mà cả hai đều *kém hạnh phúc như nhau* thì chưa phải là *thịnh vượng* cho lắm.

<figure id="fig-26-2">
  <img src="/figures/ch26/fig-26-2.jpg" alt="Hình 26.2 Ý tưởng của SVM">
  <figcaption><strong>Hình 26.2:</strong> Ý tưởng của SVM. <em>Margin</em> của một lớp được định nghĩa là khoảng cách từ các điểm gần nhất của lớp đó tới mặt phân chia. <em>Margin</em> của hai lớp phải bằng nhau và lớn nhất có thể.</figcaption>
</figure>

Xét tiếp <FigRef figs="26.2">Hình 26.2b</FigRef> khi khoảng cách từ đường phân chia tới các điểm gần nhất của mỗi lớp là như nhau. Xét hai cách phân chia bởi đường nét liền màu đen và đường nét đứt màu lục, đường nào sẽ làm cho cả hai lớp *hạnh phúc hơn*? Rõ ràng đó phải là đường nét liền màu đen vì nó tạo ra một *margin* rộng hơn.

Việc *margin* rộng hơn sẽ mang lại hiệu ứng phân lớp tốt hơn vì *sự phân chia giữa hai lớp là rạch ròi hơn*. Bài toán tối ưu trong SVM chính là bài toán đi tìm đường phân chia sao cho *margin* giữa hai lớp là lớn nhất. Đây cũng là lý do vì sao SVM còn được gọi là *maximum margin classifier*. Nguồn gốc của tên gọi *support vector machine* sẽ sớm được làm sáng tỏ.

## 26.2 Xây dựng bài toán tối ưu cho SVM {#xay-dung-bai-toan-toi-uu}

Giả sử rằng các cặp dữ liệu trong tập huấn luyện là $(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), \dots, (\mathbf{x}_N, y_N)$ với vector $\mathbf{x}_i \in \mathbb{R}^d$ thể hiện *đầu vào* của một điểm dữ liệu và $y_i$ là *nhãn* của điểm dữ liệu đó, $d$ là số chiều của dữ liệu và $N$ là số điểm dữ liệu. Giả sử rằng *nhãn* của mỗi điểm dữ liệu được xác định bởi $y_i = 1$ hoặc $y_i = -1$ giống như trong PLA.

Để dễ hình dung, chúng ta cùng làm với các ví dụ trong không gian hai chiều. Giả sử rằng các điểm màu xanh có nhãn là 1, các điểm tròn đỏ có nhãn là -1 và mặt $\mathbf{w}^T\mathbf{x} + b = w_1 x_1 + w_2 x_2 + b = 0$ là mặt phân chia giữa hai lớp (<FigRef figs="26.3">Hình 26.3</FigRef>). Hơn nữa, lớp màu xanh nằm về *phía dương*, lớp màu đỏ nằm về *phía âm* của mặt phân chia. Nếu ngược lại, ta chỉ cần đổi dấu của $\mathbf{w}$ và $b$. Ta cần đi tìm siêu phẳng được mô tả bởi các hệ số $\mathbf{w}$ và $b$.

<figure id="fig-26-3">
  <img src="/figures/ch26/fig-26-3.jpg" alt="Hình 26.3 Mặt phân chia và khoảng cách tới các điểm gần nhất">
  <figcaption><strong>Hình 26.3:</strong> Giả sử mặt phân chia có phương trình <strong>w</strong><sup><em>T</em></sup><strong>x</strong> + <em>b</em> = 0. Không mất tính tổng quát, bằng cách nhân các hệ số <strong>w</strong> và <em>b</em> với các hằng số phù hợp, ta có thể giả sử rằng điểm gần nhất của lớp màu xanh tới mặt này thoả mãn <strong>w</strong><sup><em>T</em></sup><strong>x</strong> + <em>b</em> = 1. Khi đó, điểm gần nhất của lớp đỏ thoả mãn <strong>w</strong><sup><em>T</em></sup><strong>x</strong> + <em>b</em> = −1.</figcaption>
</figure>

Ta quan sát thấy một điểm quan trọng như sau. Với cặp dữ liệu $(\mathbf{x}_n, y_n)$ bất kỳ, khoảng cách từ điểm đó tới mặt phân chia là

$$\frac{y_n(\mathbf{w}^T\mathbf{x}_n + b)}{\|\mathbf{w}\|_2}$$

Điều này có thể được nhận thấy vì theo giả sử ở trên, $y_n$ luôn cùng dấu với *phía* của $\mathbf{x}_n$. Từ đó suy ra $y_n$ cùng dấu với $(\mathbf{w}^T\mathbf{x}_n + b)$, vì vậy tử số luôn là một đại lượng không âm. Với mặt phân chia này, *margin* được tính là khoảng cách gần nhất từ một điểm (trong cả hai lớp, vì cuối cùng *margin* của cả hai lớp sẽ như nhau) tới mặt đó, tức là

$$\text{margin} = \min_{n} \frac{y_n(\mathbf{w}^T\mathbf{x}_n + b)}{\|\mathbf{w}\|_2}$$

Bài toán tối ưu của SVM chính là việc tìm $\mathbf{w}$ và $b$ sao cho *margin* này đạt giá trị lớn nhất:

$$(\mathbf{w}, b) = \arg\max_{\mathbf{w}, b} \left\{ \min_{n} \frac{y_n(\mathbf{w}^T\mathbf{x}_n + b)}{\|\mathbf{w}\|_2} \right\} = \arg\max_{\mathbf{w}, b} \left\{ \frac{1}{\|\mathbf{w}\|_2} \min_{n} y_n(\mathbf{w}^T\mathbf{x}_n + b) \right\} \tag{26.1}$$

Có một nhận xét quan trọng là nếu ta thay vector hệ số $\mathbf{w}$ bởi $k\mathbf{w}$ và $b$ bởi $kb$ trong đó $k$ là một hằng số dương *bất kỳ* thì mặt phân chia không thay đổi, tức khoảng cách từ từng điểm đến mặt phân chia không đổi, tức *margin* không đổi. Vì vậy, ta có thể giả sử

$$y_n(\mathbf{w}^T\mathbf{x}_n + b) = 1$$

**với những điểm nằm gần mặt phân chia nhất** (được khoanh tròn trong <FigRef figs="26.3">Hình 26.3</FigRef>).

Như vậy, với mọi $n$ ta luôn có

$$y_n(\mathbf{w}^T\mathbf{x}_n + b) \ge 1$$

Vậy bài toán tối ưu (26.1) có thể đưa về bài toán tối ưu có ràng buộc có dạng

$$
\begin{aligned}
(\mathbf{w}, b) &= \arg\max_{\mathbf{w}, b} \frac{1}{\|\mathbf{w}\|_2} \\
\text{thoả mãn:} &\quad y_n(\mathbf{w}^T\mathbf{x}_n + b) \ge 1, \quad \forall n = 1, 2, \dots, N
\end{aligned}
\tag{26.2}
$$

Bằng một biến đổi đơn giản, ta có thể đưa bài toán này về dạng

$$
\begin{aligned}
(\mathbf{w}, b) &= \arg\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|_2^2 \\
\text{thoả mãn:} &\quad 1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) \le 0, \quad \forall n = 1, 2, \dots, N
\end{aligned}
\tag{26.3}
$$

Ở đây, chúng ta đã lấy nghịch đảo hàm mục tiêu, bình phương nó để được một hàm khả vi, và nhân với $\frac{1}{2}$ để biểu thức đạo hàm đẹp hơn.

**Có một quan sát rất quan trọng.** Trong bài toán (26.3), hàm mục tiêu là một norm, nên là một hàm lồi. Các hàm bất đẳng thức ràng buộc là các hàm tuyến tính theo $\mathbf{w}$ và $b$, nên chúng cũng là các hàm lồi. Vậy bài toán tối ưu (26.3) có hàm mục tiêu là lồi, và các hàm ràng buộc cũng là lồi, nên nó là một bài toán lồi. Hơn nữa, nó là một quadratic programming vì hàm mục tiêu là một *quadratic form*. Thậm chí, hàm mục tiêu là *strictly convex* vì $\|\mathbf{w}\|_2^2 = \mathbf{w}^T\mathbf{I}\mathbf{w}$ và $\mathbf{I}$ là ma trận đơn vị – là một ma trận xác định dương. Từ đây có thể suy ra nghiệm cho SVM là *duy nhất*.

Đến đây thì bài toán này có thể giải được bằng các công cụ hỗ trợ tìm nghiệm cho quadratic programming, ví dụ CVXOPT. Tuy nhiên, việc giải bài toán này trở nên phức tạp khi số chiều $d$ của không gian dữ liệu và số điểm dữ liệu $N$ tăng lên cao. Thay vào đó, người ta thường giải bài toán đối ngẫu của bài toán này. Thứ nhất, bài toán đối ngẫu có những tính chất thú vị hơn khiến nó được giải một cách hiệu quả hơn. Thứ hai, trong quá trình xây dựng bài toán đối ngẫu, người ta thấy rằng SVM có thể được áp dụng cho những bài toán mà dữ liệu không nhất thiết *linearly separable*, như chúng ta sẽ thấy ở các chương sau của phần này.

### Xác định lớp cho một điểm dữ liệu mới

Sau khi đã tìm được mặt phân cách $\mathbf{w}^T\mathbf{x} + b = 0$, nhãn của bất kỳ một điểm nào sẽ được xác định đơn giản bằng

$$\operatorname{class}(\mathbf{x}) = \operatorname{sgn}(\mathbf{w}^T\mathbf{x} + b)$$

## 26.3 Bài toán đối ngẫu của SVM {#bai-toan-doi-ngau}

Nhắc lại rằng bài toán tối ưu (26.3) là một bài toán lồi. Chúng ta biết rằng nếu một bài toán lồi thoả mãn tiêu chuẩn Slater thì *strong duality* thoả mãn (xem Mục 25.3.2). Và nếu *strong duality* thoả mãn thì nghiệm của bài toán chính là nghiệm của hệ điều kiện KKT (xem Mục 25.4.2).

### 26.3.1 Kiểm tra tiêu chuẩn Slater

Trong bước này, chúng ta sẽ chứng minh bài toán tối ưu (26.3) thoả mãn điều kiện Slater. Điều kiện Slater nói rằng, nếu tồn tại $\mathbf{w}, b$ thoả mãn:

$$1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) < 0, \quad \forall n = 1, 2, \dots, N$$

thì *strong duality* thoả mãn. Việc kiểm tra này không quá phức tạp. Vì ta biết rằng luôn luôn có một siêu phẳng phân chia hai lớp nếu hai lớp đó là *linearly separable*, tức bài toán có nghiệm, nên *feasible set* của bài toán tối ưu (26.3) phải khác rỗng. Tức luôn luôn tồn tại cặp $(\mathbf{w}_0, b_0)$ sao cho

$$1 - y_n(\mathbf{w}_0^T\mathbf{x}_n + b_0) \le 0, \quad \forall n = 1, 2, \dots, N \tag{26.4}$$

$$\Leftrightarrow 2 - y_n(2\mathbf{w}_0^T\mathbf{x}_n + 2b_0) \le 0, \quad \forall n = 1, 2, \dots, N \tag{26.5}$$

Vậy ta chỉ cần chọn $\mathbf{w}_1 = 2\mathbf{w}_0$ và $b_1 = 2b_0$, ta sẽ có:

$$1 - y_n(\mathbf{w}_1^T\mathbf{x}_n + b_1) \le -1 < 0, \quad \forall n = 1, 2, \dots, N$$

Từ đó suy ra điều kiện Slater thoả mãn.

### 26.3.2 Lagrangian của bài toán SVM

Lagrangian của bài toán (26.3) là

$$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\lambda}) = \frac{1}{2}\|\mathbf{w}\|_2^2 + \sum_{n=1}^{N} \lambda_n(1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)) \tag{26.6}$$

với $\boldsymbol{\lambda} = [\lambda_1, \lambda_2, \dots, \lambda_N]^T$ và $\lambda_n \ge 0, \forall n = 1, 2, \dots, N$.

### 26.3.3 Hàm đối ngẫu Lagrange

Theo định nghĩa, hàm đối ngẫu Lagrange là

$$g(\boldsymbol{\lambda}) = \min_{\mathbf{w}, b} \mathcal{L}(\mathbf{w}, b, \boldsymbol{\lambda})$$

với $\boldsymbol{\lambda} \succeq 0$. Việc tìm giá trị nhỏ nhất của hàm này theo $\mathbf{w}$ và $b$ có thể được thực hiện bằng cách giải hệ phương trình đạo hàm của $\mathcal{L}(\mathbf{w}, b, \boldsymbol{\lambda})$ theo $\mathbf{w}$ và $b$ bằng 0:

$$\nabla_{\mathbf{w}}\mathcal{L}(\mathbf{w}, b, \boldsymbol{\lambda}) = \mathbf{w} - \sum_{n=1}^{N} \lambda_n y_n \mathbf{x}_n = \mathbf{0} \Rightarrow \mathbf{w} = \sum_{n=1}^{N} \lambda_n y_n \mathbf{x}_n \tag{26.7}$$

$$\nabla_b\mathcal{L}(\mathbf{w}, b, \boldsymbol{\lambda}) = \sum_{n=1}^{N} \lambda_n y_n = 0 \tag{26.8}$$

Thay (26.7) và (26.8) vào (26.6) ta thu được $g(\boldsymbol{\lambda})$[^1]:

$$g(\boldsymbol{\lambda}) = \sum_{n=1}^{N} \lambda_n - \frac{1}{2} \sum_{n=1}^{N} \sum_{m=1}^{N} \lambda_n \lambda_m y_n y_m \mathbf{x}_n^T \mathbf{x}_m \tag{26.9}$$

Hàm $g(\boldsymbol{\lambda})$ trong (26.9) **là hàm số quan trọng nhất trong SVM**, chúng ta sẽ thấy rõ hơn trong chương Kernel SVM.

Bằng cách ký hiệu ma trận

$$\mathbf{V} = [y_1\mathbf{x}_1, y_2\mathbf{x}_2, \dots, y_N\mathbf{x}_N]$$

và vector $\mathbf{1} = [1, 1, \dots, 1]^T$, ta có thể viết lại $g(\boldsymbol{\lambda})$ dưới dạng[^2]

$$g(\boldsymbol{\lambda}) = -\frac{1}{2}\boldsymbol{\lambda}^T\mathbf{V}^T\mathbf{V}\boldsymbol{\lambda} + \mathbf{1}^T\boldsymbol{\lambda}. \tag{26.10}$$

Nếu đặt $\mathbf{K} = \mathbf{V}^T\mathbf{V}$ thì $\mathbf{K}$ là một ma trận nửa xác định dương. Thật vậy, với mọi vector $\boldsymbol{\lambda}$, ta có $\boldsymbol{\lambda}^T\mathbf{K}\boldsymbol{\lambda} = \boldsymbol{\lambda}^T\mathbf{V}^T\mathbf{V}\boldsymbol{\lambda} = \|\mathbf{V}\boldsymbol{\lambda}\|_2^2 \ge 0$. Vậy $g(\boldsymbol{\lambda}) = -\frac{1}{2}\boldsymbol{\lambda}^T\mathbf{K}\boldsymbol{\lambda} + \mathbf{1}^T\boldsymbol{\lambda}$ là một hàm *concave*.

### 26.3.4 Bài toán đối ngẫu Lagrange

Từ đó, kết hợp hàm đối ngẫu Lagrange và các điều kiện ràng buộc của $\boldsymbol{\lambda}$, ta sẽ thu được bài toán đối ngẫu Lagrange của bài toán (26.3) có dạng

$$
\begin{aligned}
\boldsymbol{\lambda} &= \arg\max_{\boldsymbol{\lambda}} g(\boldsymbol{\lambda}) \\
\text{thoả mãn:} &\quad \boldsymbol{\lambda} \succeq 0 \\
&\quad \sum_{n=1}^{N} \lambda_n y_n = 0
\end{aligned}
\tag{26.11}
$$

Ràng buộc thứ hai được lấy từ (26.8). Đây là một bài toán lồi vì ta đang đi tìm giá trị lớn nhất của một hàm mục tiêu là *concave* trên một *polyhedron*[^3]. Hơn nữa, bài toán này là một quadratic programming và cũng có thể được giải bằng các thư viện như CVXOPT.

Trong bài toán đối ngẫu này, số lượng tham số phải tìm là $N$, là chiều của $\boldsymbol{\lambda}$, cũng chính là số điểm dữ liệu. Trong khi đó, với bài toán gốc (26.3), số tham số phải tìm là $d + 1$, là tổng số chiều của $\mathbf{w}$ và $b$, tức số chiều của mỗi điểm dữ liệu cộng với 1. Trong rất nhiều trường hợp, số điểm dữ liệu có được trong tập huấn luyện lớn hơn số chiều dữ liệu rất nhiều. Nếu giải trực tiếp bằng các công cụ giải quadratic programming, có thể bài toán đối ngẫu còn phức tạp hơn (tốn thời gian hơn) so với bài toán gốc. Tuy nhiên, điều hấp dẫn của bài toán đối ngẫu này đến từ cấu trúc đặc biệt của hệ điều kiện KKT. Ngoài ra, dạng đặc biệt của bài toán đối ngẫu giúp các nhà khoa học đã phát triển thêm một dạng tổng quát của SVM, khiến nó hoạt động cả với trường hợp dữ liệu hai lớp là không *linearly separable*. Chúng ta sẽ bàn kỹ tới trường hợp này trong chương Kernel SVM.

### 26.3.5 Điều kiện KKT

Quay trở lại bài toán, vì đây là một bài toán lồi và *strong duality* thoả mãn, nghiệm của bài toán sẽ thoả mãn hệ điều kiện KKT sau đây với biến số là $\mathbf{w}, b$ và $\boldsymbol{\lambda}$.

$$1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) \le 0, \quad \forall n = 1, 2, \dots, N \tag{26.12}$$

$$\lambda_n \ge 0, \quad \forall n = 1, 2, \dots, N \tag{26.13}$$

$$\lambda_n(1 - y_n(\mathbf{w}^T\mathbf{x}_n + b)) = 0, \quad \forall n = 1, 2, \dots, N \tag{26.14}$$

$$\mathbf{w} = \sum_{n=1}^{N} \lambda_n y_n \mathbf{x}_n \tag{26.15}$$

$$\sum_{n=1}^{N} \lambda_n y_n = 0 \tag{26.16}$$

Trong những điều kiện trên, điều kiện (26.14) là thú vị nhất. Từ đó ta có thể suy ra ngay, với $n$ bất kỳ, hoặc $\lambda_n = 0$ hoặc $1 - y_n(\mathbf{w}^T\mathbf{x}_n + b) = 0$. Trường hợp thứ hai chính là $\mathbf{w}^T\mathbf{x}_n + b = y_n$, với chú ý rằng $y_n^2 = 1, \forall n$.

Những điểm thoả mãn $\mathbf{w}^T\mathbf{x}_n + b = y_n$ chính là những điểm nằm gần mặt phân chia nhất, là những điểm được khoanh tròn trong <FigRef figs="26.3">Hình 26.3</FigRef>. Hai đường thẳng $\mathbf{w}^T\mathbf{x}_n + b = \pm 1$ *tựa* lên các điểm thoả mãn $\mathbf{w}^T\mathbf{x}_n + b = y_n$. Những điểm (vector) thoả mãn $\mathbf{w}^T\mathbf{x}_n + b = y_n$ còn được gọi là các *support vector*. Và từ đó, cái tên *support vector machine* ra đời.

Một quan sát khác, số lượng những điểm thoả mãn $\mathbf{w}^T\mathbf{x}_n + b = y_n$ thường chiếm số lượng rất nhỏ trong số $N$ điểm của tập huấn luyện. Chỉ cần dựa trên những *support vector* này, chúng ta hoàn toàn có thể xác định được mặt phân cách cần tìm. Nói cách khác, hầu hết các $\lambda_n$ bằng 0, tức $\boldsymbol{\lambda}$ là một *sparse vector*. Support vector machine vì vậy còn được xếp vào *sparse models*. Các *sparse models* thường có cách giải hiệu quả hơn các mô hình tương tự với nghiệm là *dense* (hầu hết các phần tử khác 0). Đây chính là lý do thứ hai của việc bài toán đối ngẫu SVM được quan tâm nhiều hơn là bài toán gốc.

Tiếp tục phân tích, với những bài toán có số điểm dữ liệu $N$ nhỏ, ta có thể giải hệ điều kiện KKT phía trên bằng cách xét các trường hợp $\lambda_n = 0$ hoặc $\lambda_n \neq 0$. Tổng số trường hợp phải xét là $2^N$. Với $N > 50$ (thường là như thế), đây là một con số rất lớn, giải bằng cách này sẽ không khả thi. Phương pháp thường được dùng để giải hệ này là *sequential minimal optimization* (SMO) [Pla98, ZYX+08]. Trong phương pháp này, các cặp hai nhân tử Lagrange (hai thành phần của $\boldsymbol{\lambda}$) được chọn ra để tối ưu tại mỗi vòng lặp. Trong các bài báo trên, việc chọn cặp như thế nào được nêu rõ. Việc này được thực hiện nhiều lần cho tới khi thuật toán hội tụ [Bis06].

Chúng ta sẽ không đi sâu tiếp vào việc giải hệ KKT như thế nào, trong phần tiếp theo chúng ta sẽ giải bài toán tối ưu (26.11) bằng CVXOPT với một ví dụ nhỏ và bằng thư viện `sklearn` (có thể áp dụng cho trường hợp nhiều điểm dữ liệu và nhiều chiều dữ liệu hơn).

Sau khi tìm được $\boldsymbol{\lambda}$ từ bài toán (26.11), ta có thể suy ra được $\mathbf{w}$ dựa vào (26.15) và $b$ dựa vào (26.14) và (26.16). Rõ ràng ta chỉ cần quan tâm tới $\lambda_n \neq 0$.

Đặt $\mathcal{S} = \{n : \lambda_n \neq 0\}$ và $N_{\mathcal{S}}$ là số phần tử của tập $\mathcal{S}$. Theo (26.15), $\mathbf{w}$ được tính bằng

$$\mathbf{w} = \sum_{m \in \mathcal{S}} \lambda_m y_m \mathbf{x}_m \tag{26.17}$$

Với mỗi $n \in \mathcal{S}$, ta có

$$1 = y_n(\mathbf{w}^T\mathbf{x}_n + b) \Leftrightarrow b = y_n - \mathbf{w}^T\mathbf{x}_n$$

Mặc dù từ chỉ một cặp $(\mathbf{x}_n, y_n)$, ta có thể suy ra ngay được $b$ nếu đã biết $\mathbf{w}$, một phiên bản khác để tính $b$ thường được sử dụng và được cho là *ổn định hơn trong tính toán* (*numerically more stable*) là *trung bình cộng*[^4] của tất cả các $b$ tính được theo mỗi $n \in \mathcal{S}$

$$b = \frac{1}{N_{\mathcal{S}}} \sum_{n \in \mathcal{S}} (y_n - \mathbf{w}^T\mathbf{x}_n) = \frac{1}{N_{\mathcal{S}}} \sum_{n \in \mathcal{S}} \left( y_n - \sum_{m \in \mathcal{S}} \lambda_m y_m \mathbf{x}_m^T \mathbf{x}_n \right) \tag{26.18}$$

Để xác định một điểm $\mathbf{x}$ mới thuộc vào lớp nào, ta cần xác định dấu của biểu thức

$$\mathbf{w}^T\mathbf{x} + b = \sum_{m \in \mathcal{S}} \lambda_m y_m \mathbf{x}_m^T\mathbf{x} + \frac{1}{N_{\mathcal{S}}} \sum_{n \in \mathcal{S}} \left( y_n - \sum_{m \in \mathcal{S}} \lambda_m y_m \mathbf{x}_m^T \mathbf{x}_n \right)$$

Biểu thức này phụ thuộc vào cách tính tích vô hướng giữa $\mathbf{x}$ và từng $\mathbf{x}_m \in \mathcal{S}$. Nhận xét quan trọng này sẽ giúp ích cho chúng ta trong chương Kernel SVM.

## 26.4 Lập trình tìm nghiệm cho SVM {#lap-trinh-tim-nghiem}

Trong mục này, chúng ta cùng tìm nghiệm cho SVM bằng hai cách khác nhau. Cách thứ nhất dựa theo bài toán (26.11) và các công thức (26.18) và (26.17). Cách thứ hai sử dụng trực tiếp thư viện `sklearn`. Cách thứ nhất giúp chứng minh tính đúng đắn của các công thức đã xây dựng. Cách thứ hai sẽ giúp các bạn biết cách áp dụng SVM vào dữ liệu thực tế.

### 26.4.1 Tìm nghiệm theo công thức

Trước tiên chúng ta gọi các thư viện cần dùng và tạo dữ liệu giả (dữ liệu này được sử dụng trong các hình vẽ từ đầu chương. Ta thấy rằng hai class là *linearly separable*).

```python
from __future__ import print_function
import numpy as np
np.random.seed(22)
# simulated samples
means = [[2, 2], [4, 2]]
cov = [[.3, .2], [.2, .3]]
N = 10
X0 = np.random.multivariate_normal(means[0], cov, N) # blue class data
X1 = np.random.multivariate_normal(means[1], cov, N) # red class data
X = np.concatenate((X0, X1), axis = 0)               # all data
y = np.concatenate((np.ones(N), -np.ones(N)), axis = 0) # label
# solving the dual problem (variable: lambda)
from cvxopt import matrix, solvers
V = np.concatenate((X0, -X1), axis = 0) # V in the book
Q = matrix(V.dot(V.T))
p = matrix(-np.ones((2*N, 1))) # objective function 1/2 lambda^T*Q*lambda - 1^T*lambda
# build A, b, G, h
G = matrix(-np.eye(2*N))
h = matrix(np.zeros((2*N, 1)))
A = matrix(y.reshape(1, -1))
b = matrix(np.zeros((1, 1)))
solvers.options['show_progress'] = False
sol = solvers.qp(Q, p, G, h, A, b)
l = np.array(sol['x']) # solution lambda

# calculate w and b
w = Xbar.T.dot(l)
S = np.where(l > 1e-8)[0] # support set, 1e-8 to avoid small value of l.
b = np.mean(y[S].reshape(-1, 1) - X[S,:].dot(w))
print('Number of suport vectors = ', S.size)
print('w = ', w.T)
print('b = ', b)
```

*Kết quả:*

```text
Number of suport vectors =  3
w =  [[-2.00984382  0.64068336]]
b =  4.66856068329
```

Như vậy trong số 20 điểm dữ liệu của cả hai lớp, chỉ có ba điểm nằm trong *support set*, tức có ba điểm đóng vai trò là các *support vector*. Ba điểm này giúp xây dựng đường thẳng phân chia với `w` và `b` như đã tính được. Kết quả tìm được được minh hoạ trong <FigRef figs="26.4">Hình 26.4</FigRef>. Đường màu đen đậm ở giữa chính là mặt phân cách tìm được bằng SVM. Các đường đen mảnh thể hiện các đường thẳng *tựa* lên các *support vector* được khoanh tròn.

<figure id="fig-26-4">
  <img src="/figures/ch26/fig-26-4.jpg" alt="Hình 26.4 Minh hoạ nghiệm tìm được bởi SVM">
  <figcaption><strong>Hình 26.4:</strong> Minh hoạ nghiệm tìm được bởi SVM. Tất cả các điểm nằm trong vùng có nền màu lam nhạt sẽ được phân vào cùng lớp với các điểm màu lam. Điều tương tự xảy ra với các điểm nằm trên nền màu đỏ nhạt.</figcaption>
</figure>

Các hình vẽ và source code trong bài có thể được tìm thấy tại <https://goo.gl/VKBgVG>.

### 26.4.2 Tìm nghiệm theo thư viện

Chúng ta sẽ sử dụng hàm `sklearn.svm.SVC` ở đây. Các bài toán thực tế thường sử dụng thư viện libsvm được viết trên ngôn ngữ C, có API cho Python và Matlab.

Nếu dùng thư viện thì sẽ như sau:

```python
# solution by sklearn
from sklearn.svm import SVC

model = SVC(kernel = 'linear', C = 1e5) # just a big number
model.fit(X, y)

w = model.coef_
b = model.intercept_
print('w = ', w)
print('b = ', b)
```

*Kết quả:*

```text
w =  [[-2.00971102  0.64194082]]
b =  [ 4.66595309]
```

Kết quả này khá giống với kết quả chúng ta tìm được ở phần trên, với cách làm đơn giản hơn rất nhiều. Có rất nhiều tuỳ chọn cho SVM, trong đó có thuộc tính `kernel`, các bạn sẽ dần thấy trong các chương sau.

## 26.5 Tóm tắt và thảo luận {#tom-tat-va-thao-luan}

- Với bài toán phân lớp nhị phân mà hai lớp dữ liệu là *linearly separable*, có vô số các mặt phân cách phẳng giúp phân chia hai lớp đó. Khoảng cách gần nhất từ một điểm dữ liệu tới mặt phân cách ấy được gọi là *margin* của bộ phân lớp với ranh giới là mặt phẳng đó.
- Support vector machine là bài toán đi tìm mặt phân cách sao cho *margin* có được là lớn nhất, đồng nghĩa với việc các điểm dữ liệu có một *khoảng cách an toàn* tới mặt phân cách.
- Bài toán tối ưu trong SVM là một bài toán *convex* với hàm mục tiêu là *strictly convex*, vì vậy, *local optimum* cũng là *global optimum* của bài toán. Hơn nữa, bài toán tối ưu đó là một *quadratic programming* (QP).
- Mặc dù có thể trực tiếp giải SVM qua bài toán *primal*, thông thường người ta thường giải bài toán *dual*. Bài toán *dual* cũng là một QP nhưng nghiệm là *sparse* nên có những phương pháp giải hiệu quả hơn.

[^1]: Phần chứng minh coi như một bài tập nhỏ cho bạn đọc.
[^2]: Phần chứng minh coi như một bài tập nhỏ khác cho bạn đọc.
[^3]: Không chỉ riêng với bài toán tối ưu của SVM, các bài toán đối ngẫu luôn là bài toán lồi. Ở đây chúng ta chỉ khẳng định lại tính chất đó.
[^4]: Việc này cũng giống như cách làm trong các thí nghiệm vật lý. Để đo một đại lượng, người ta thường thực hiện việc đo nhiều lần rồi lấy kết quả trung bình để tránh sai số. Ở đây, về mặt toán học, $b$ phải như nhau theo mọi cách tính; tuy nhiên, khi tính toán bằng máy tính, chúng ta có thể gặp các sai số nhỏ. Việc lấy trung bình sẽ làm giảm sai số đó.
