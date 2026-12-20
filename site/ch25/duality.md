---
title: "Chương 25: Duality"
description: "Chương 25: Duality — nhân tử Lagrange, hàm đối ngẫu Lagrange, bài toán đối ngẫu, weak duality, strong duality, điều kiện Slater, complementary slackness và điều kiện tối ưu KKT."
---

# Chương 25: Duality

## 25.1 Giới thiệu {#gioi-thieu}

Trong Chương 23, chúng ta đã làm quen với các khái niệm về tập hợp lồi và hàm số lồi. Tiếp theo đó, trong Chương 24, chúng ta đã thảo luận các bài toán tối ưu lồi, cách nhận dạng và cách sử dụng thư viện để giải các bài toán tối ưu lồi cơ bản. Trong chương này, chúng ta sẽ tiếp tục tiếp cận một cách sâu hơn: các điều kiện về nghiệm của các bài toán tối ưu, cả lồi và không lồi; *bài toán đối ngẫu (dual problem)* và điều kiện KKT.

Trước tiên chúng ta xét bài toán mà ràng buộc chỉ là một phương trình:

$$
\begin{aligned}
\mathbf{x} &= \arg\min_{\mathbf{x}} f_0(\mathbf{x}) \\
\text{thoả mãn:} \quad f_1(\mathbf{x}) &= 0
\end{aligned} \tag{25.1}
$$

Bài toán này là bài toán tổng quát, không nhất thiết phải lồi. Tức hàm mục tiêu và hàm ràng buộc không nhất thiết phải lồi. Bài toán này có thể được giải bằng phương pháp nhân tử Lagrange (xem Phụ Lục A). Cụ thể, xét hàm số $\mathcal{L}(\mathbf{x}, \lambda) = f_0(\mathbf{x}) + \lambda f_1(\mathbf{x})$. Chú ý rằng, trong hàm số này, chúng ta có thêm một biến nữa là $\lambda$, biến này được gọi là *nhân tử Lagrange (Lagrange multiplier)*. Hàm số $\mathcal{L}(\mathbf{x}, \lambda)$ được gọi là *hàm hỗ trợ (auxiliary function)*, hay *the Lagrangian*. Người ta đã chứng minh được rằng, điểm *optimal value* của bài toán (25.1) thoả mãn điều kiện $\nabla_{\mathbf{x},\lambda}\mathcal{L}(\mathbf{x}, \lambda) = 0$. Điều này tương đương với

$$
\begin{align}
\nabla_{\mathbf{x}} f_0(\mathbf{x}) + \lambda \nabla_{\mathbf{x}} f_1(\mathbf{x}) &= 0 \tag{25.2} \\
f_1(\mathbf{x}) &= 0 \tag{25.3}
\end{align}
$$

Để ý rằng điều kiện thứ hai chính là $\nabla_{\lambda}\mathcal{L}(\mathbf{x}, \lambda) = 0$, và cũng chính là ràng buộc trong bài toán (25.1). Việc giải hệ phương trình (25.2) - (25.3), trong nhiều trường hợp, đơn giản hơn việc trực tiếp đi tìm *optimal value* của bài toán (25.1). Một vài ví dụ về phương pháp nhân tử Lagrange có thể được tìm thấy tại Phụ Lục A.

## 25.2 Hàm đối ngẫu Lagrange {#ham-doi-ngau-lagrange}

### 25.2.1 Lagrangian

Với bài toán tối ưu tổng quát

$$
\begin{aligned}
\mathbf{x}^* &= \arg\min_{\mathbf{x}} f_0(\mathbf{x}) \\
\text{thoả mãn:} \quad f_i(\mathbf{x}) &\le 0, \quad i = 1, 2, \dots, m \\
h_j(\mathbf{x}) &= 0, \quad j = 1, 2, \dots, p
\end{aligned} \tag{25.4}
$$

với miền xác định $\mathcal{D} = \left(\cap_{i=0}^{m} \mathbf{dom}\,f_i\right) \cap \left(\cap_{j=1}^{p} \mathbf{dom}\,h_j\right)$. Chú ý rằng, chúng ta đang không giả sử về tính chất lồi của hàm tối ưu hay các hàm ràng buộc ở đây. Giả sử duy nhất ở đây là $\mathcal{D} \neq \emptyset$ (tập rỗng). Bài toán tối ưu này còn được gọi là *bài toán chính (primal problem)*.

*Lagrangian* cũng được xây dựng tương tự với mỗi nhân tử Lagrange cho một (bất) phương trình ràng buộc:

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f_0(\mathbf{x}) + \sum_{i=1}^{m} \lambda_i f_i(\mathbf{x}) + \sum_{j=1}^{p} \nu_j h_j(\mathbf{x})
$$

với $\boldsymbol{\lambda} = [\lambda_1, \lambda_2, \dots, \lambda_m]; \boldsymbol{\nu} = [\nu_1, \nu_2, \dots, \nu_p]$ là các vectors và được gọi là *biến đối ngẫu (dual variables)* hoặc *vector nhân tử Lagrange (Lagrange multiplier vectors)*. Lúc này nếu biến chính $\mathbf{x} \in \mathbb{R}^n$ thì tổng số biến của hàm số này sẽ là $n + m + p$.

### 25.2.2 Hàm đối ngẫu Lagrange

*Hàm đối ngẫu Lagrange (the Lagrange dual function)* của bài toán tối ưu (hoặc gọn là *hàm số đối ngẫu*) (25.4) là một hàm của các biến đối ngẫu $\boldsymbol{\lambda}$ và $\boldsymbol{\nu}$, được định nghĩa là giá trị nhỏ nhất theo $\mathbf{x}$ của *Lagrangian*:

$$
g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \left( f_0(\mathbf{x}) + \sum_{i=1}^{m} \lambda_i f_i(\mathbf{x}) + \sum_{j=1}^{p} \nu_j h_j(\mathbf{x}) \right) \tag{25.5}
$$

Nếu *Lagrangian* không bị chặn dưới, hàm đối ngẫu tại $\boldsymbol{\lambda}, \boldsymbol{\nu}$ sẽ lấy giá trị $-\infty$.

**Đặc biệt quan trọng:**

- $\inf$ được lấy trên miền $\mathbf{x} \in \mathcal{D}$, tức miền xác định của bài toán (là giao của miền xác định của mọi hàm trong bài toán). Miền xác định này khác với *feasible set* – là tập hợp các điểm thoả mãn các ràng buộc. *Feasible set* là một tập con của miền xác định $\mathcal{D}$.
- Với mỗi $\mathbf{x}$, *Lagrangian* là một hàm *affine* của $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, tức là một hàm vừa convex, vừa concave. Vậy, hàm đối ngẫu chính là một pointwise infimum của (có thể vô hạn) các hàm concave, tức là một hàm concave. Vậy **hàm đối ngẫu của một bài toán tối ưu bất kỳ là một hàm concave, bất kể bài toán ban đầu có phải là convex hay không.** Nhắc lại rằng *pointwise supremum* của các hàm *convex* là một hàm *convex*, và một hàm là *concave* nếu khi đổi dấu hàm đó, ta được một hàm *convex* (xem thêm Mục 23.3.2).

### 25.2.3 Chặn dưới của giá trị tối ưu

Nếu $p^*$ là optimal value (giá trị tối ưu) của bài toán (25.4) thì với các biến đối ngẫu $\lambda_i \ge 0, \forall i$ và $\boldsymbol{\nu}$ bất kỳ, chúng ta sẽ có

$$
g(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^* \tag{25.6}
$$

Tính chất này có thể được chứng minh như sau. Giả sử $\mathbf{x}_0$ là một điểm *feasible* bất kỳ của bài toán (25.4), tức thoả mãn các điều kiện ràng buộc $f_i(\mathbf{x}_0) \le 0, \forall i = 1, \dots, m; h_j(\mathbf{x}_0) = 0, \forall j = 1, \dots, p$, ta sẽ có

$$
\mathcal{L}(\mathbf{x}_0, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f_0(\mathbf{x}_0) + \sum_{i=1}^{m} \underbrace{\lambda_i f_i(\mathbf{x}_0)}_{\le 0} + \sum_{j=1}^{p} \underbrace{\nu_j h_j(\mathbf{x}_0)}_{= 0} \le f_0(\mathbf{x}_0)
$$

Vì điều này đúng với mọi $\mathbf{x}_0$ *feasible*, ta sẽ có tính chất quan trọng sau đây:

$$
g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}_0, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le f_0(\mathbf{x}_0).
$$

Khi $\mathbf{x}_0 = \mathbf{x}^*$ (optimal point), $f_0(\mathbf{x}_0) = p^*$, ta suy ra bất đẳng thức (25.6). Bất đẳng thức quan trọng này chỉ ra rằng giá trị tối ưu của hàm mục tiêu trong dual problem (25.4) không nhỏ hơn giá trị lớn nhất của hàm đối ngẫu Lagrange $g(\boldsymbol{\lambda}, \boldsymbol{\nu})$.

### 25.2.4 Ví dụ

**Ví dụ 1:** Xét bài toán tối ưu

$$
\begin{aligned}
x &= \arg\min_{x} x^2 + 10\sin(x) + 10 \\
\text{thoả mãn:} \quad (x - 2)^2 &\le 4
\end{aligned} \tag{25.7}
$$

Với bài toán này, miền xác định $\mathcal{D} = \mathbb{R}$ nhưng *feasible set* là $0 \le x \le 4$. Đồ thị của hàm mục tiêu được minh hoạ bởi đường đậm màu lam trong <FigRef figs="25.1">Hình 25.1a</FigRef>. Hàm số ràng buộc $f_1(x) = (x - 2)^2 - 4$ được cho bởi đường nét đứt màu lục. Optimal value của bài toán này có thể được nhận ra là điểm trên đồ thị có hoành độ bằng $0$ (là điểm nhỏ nhất trên đường màu lam trong đoạn $[0, 4]$). Chú ý rằng hàm mục tiêu ở đây không phải là hàm lồi nên bài toán tối ưu này cũng không phải là lồi, mặc dù hàm bất phương trình ràng buộc $f_1(x)$ là lồi.

*Lagrangian* của bài toán này có dạng

$$
\mathcal{L}(x, \lambda) = x^2 + 10\sin(x) + 10 + \lambda((x - 2)^2 - 4)
$$

Các đường dấu chấm màu đỏ trong <FigRef figs="25.1">Hình 25.1a</FigRef> là các đường ứng với các $\lambda$ khác nhau. Vùng bị chặn giữa hai đường thẳng đứng màu đen thể hiện miền *feasible* của bài toán tối ưu.

Với mỗi $\lambda$, *dual function* được định nghĩa là:

$$
g(\lambda) = \inf_{x} \left( x^2 + 10\sin(x) + 10 + \lambda((x - 2)^2 - 4) \right), \quad \lambda \ge 0.
$$

<figure id="fig-25-1">
  <img src="/figures/ch25/fig-25-1.jpg" alt="Hình 25.1 Ví dụ về dual function">
  <figcaption><strong>Hình 25.1:</strong> Ví dụ về dual function. (a) Đường màu lam đậm thể hiện hàm mục tiêu. Đường nét đứt màu lục thể hiện hàm số ràng buộc. Các đường nét đứt màu đỏ thể hiện dual function ứng với các λ khác nhau. (b) Đường nét đứt thể hiện giá trị tối ưu của bài toán. Đường màu đỏ thể hiện dual function. Với mọi λ, giá trị của hàm dual function nhỏ hơn hoặc bằng giá trị tối ưu của bài toán gốc (source code cho hình vẽ này có thể được tìm thấy tại <a href="https://goo.gl/jZiRCp">https://goo.gl/jZiRCp</a>).</figcaption>
</figure>

Từ <FigRef figs="25.1">Hình 25.1a</FigRef>, ta có thể thấy ngay rằng với các $\lambda$ khác nhau, giá trị của $g(\lambda)$ hoặc tại điểm có hoành độ bằng $0$ của đường màu lam, hoặc tại một điểm thấp hơn điểm đó. Đồ thị của hàm $g(\lambda)$ được cho bởi đường liền màu đỏ ở <FigRef figs="25.1">Hình 25.1b</FigRef>. Đường nét đứt màu lam thể hiện *optimal value* của bài toán tối ưu ban đầu. Ta có thể thấy ngay hai điều:

- Đường liền màu đỏ luôn nằm dưới (hoặc có đoạn trùng) với đường nét đứt màu lam.
- Hàm $g(\lambda)$ có dạng một hàm concave, tức nếu ta *lật* đồ thị này theo chiều trên-dưới thì đạt được đồ thị của một hàm convex.

Source code cho <FigRef figs="25.1">Hình 25.1</FigRef> có thể được tìm thấy tại <https://goo.gl/jZiRCp>.

**Ví dụ 2:** Xét một bài toán linear programming:

$$
\begin{aligned}
\mathbf{x} &= \arg\min_{\mathbf{x}} \mathbf{c}^T\mathbf{x} \\
\text{thoả mãn:} \quad \mathbf{Ax} &= \mathbf{b} \\
\mathbf{x} &\succeq 0
\end{aligned} \tag{25.8}
$$

Hàm ràng buộc cuối cùng có thể được viết lại là: $f_i(\mathbf{x}) = -x_i, i = 1, \dots, n$. Lagrangian của bài toán này là

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = \mathbf{c}^T\mathbf{x} - \sum_{i=1}^{n} \lambda_i x_i + \boldsymbol{\nu}^T(\mathbf{Ax} - \mathbf{b}) = -\mathbf{b}^T\boldsymbol{\nu} + (\mathbf{c} + \mathbf{A}^T\boldsymbol{\nu} - \boldsymbol{\lambda})^T\mathbf{x}
$$

(đừng quên điều kiện $\boldsymbol{\lambda} \succeq 0$.) Dual function của nó là

$$
g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = -\mathbf{b}^T\boldsymbol{\nu} + \inf_{\mathbf{x}} (\mathbf{c} + \mathbf{A}^T\boldsymbol{\nu} - \boldsymbol{\lambda})^T\mathbf{x} \tag{25.9}
$$

Nhận thấy rằng một hàm tuyến tính $\mathbf{d}^T\mathbf{x}$ của $\mathbf{x}$ bị chặn dưới khi và chỉ khi $\mathbf{d} = 0$. Vì chỉ nếu một phần tử $d_i$ của $\mathbf{d}$ khác $0$, ta chỉ cần chọn $x_i$ rất lớn và ngược dấu với $d_i$, ta sẽ có một giá trị nhỏ tuỳ ý. Nói cách khác, $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = -\infty$ trừ khi $\mathbf{c} + \mathbf{A}^T\boldsymbol{\nu} - \boldsymbol{\lambda} = 0$. Tóm lại,

$$
g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \begin{cases}
-\mathbf{b}^T\boldsymbol{\nu} & \text{nếu } \mathbf{c} + \mathbf{A}^T\boldsymbol{\nu} - \boldsymbol{\lambda} = 0 \\
-\infty & \text{o.w.}
\end{cases} \tag{25.10}
$$

Trường hợp thứ hai khi $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = -\infty$ chúng ta sẽ gặp rất nhiều sau này. Trường hợp này không nhiều thú vị vì hiển nhiên $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^*$. Vì mục đích chính là đi tìm chặn dưới của $p^*$ nên ta sẽ chỉ quan tâm tới các giá trị của $\boldsymbol{\lambda}$ và $\boldsymbol{\nu}$ sao cho $g(\boldsymbol{\lambda}, \boldsymbol{\nu})$ càng lớn càng tốt. Trong bài toán này, ta sẽ quan tâm tới các $\boldsymbol{\lambda}$ và $\boldsymbol{\nu}$ sao cho $\mathbf{c} + \mathbf{A}^T\boldsymbol{\nu} - \boldsymbol{\lambda} = 0$.

## 25.3 Bài toán đối ngẫu Lagrange {#bai-toan-doi-ngau-lagrange}

Với mỗi cặp $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, hàm đối ngẫu Lagrange cho chúng ta một chặn dưới cho *optimal value* $p^*$ của bài toán gốc (25.4). Câu hỏi đặt ra là: với cặp giá trị nào của $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, chúng ta sẽ có một chặn dưới tốt nhất của $p^*$? Nói cách khác, ta cần đi giải bài toán

$$
\begin{aligned}
\boldsymbol{\lambda}^*, \boldsymbol{\nu}^* &= \arg\max_{\boldsymbol{\lambda}, \boldsymbol{\nu}} g(\boldsymbol{\lambda}, \boldsymbol{\nu}) \\
\text{thoả mãn:} \quad \boldsymbol{\lambda} &\succeq 0
\end{aligned} \tag{25.11}
$$

Quan trọng, vì hàm $g(\boldsymbol{\lambda}, \boldsymbol{\nu})$ là *concave* và hàm ràng buộc $f_i(\boldsymbol{\lambda}) = -\lambda_i$ là các hàm *convex*. Vậy bài toán (25.11) chính là một bài toán convex. Vì vậy trong nhiều trường hợp, lời giải có thể dễ tìm hơn là bài toán gốc. Chú ý rằng, bài toán tối ưu này là convex bất kể bài toán gốc (25.4) có là convex hay không.

Bài toán tối ưu này được gọi là *bài toán đối ngẫu Lagrange (Lagrange dual problem)* ứng với bài toán chính (25.4). Ngoài ra, có một khái niệm nữa được gọi là *dual feasible* tức là *feasible set* của bài toán đối ngẫu, bao gồm điều kiện $\boldsymbol{\lambda} \succeq 0$ và điều kiện ẩn $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ (điều kiện này được thêm vào vì ta chỉ quan tâm tới các $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ sao cho hàm mục tiêu của bài toán đối ngẫu càng lớn càng tốt). Nghiệm của bài toán đối ngẫu (25.11), được ký hiệu là $(\boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)$, được gọi là *dual optimal* hoặc *optimal Lagrange multipliers*.

Chú ý rằng điều kiện ẩn $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$, trong nhiều trường hợp, cũng có thể được viết cụ thể. Quay lại với ví dụ phía trên, điều kiện ẩn có thể được viết thành $\mathbf{c} + \mathbf{A}^T\boldsymbol{\nu} - \boldsymbol{\lambda} = 0$. Đây là một hàm affine. Vì vậy, khi có thêm ràng buộc này, ta vẫn được một bài toán lồi.

### 25.3.1 Weak duality

Ký hiệu giá trị tối ưu của bài toán đối ngẫu (25.11) là $d^*$. Theo (25.6), ta đã biết rằng $d^* \le p^*$. Tính chất đơn giản này được gọi là *weak duality*. Tuy đơn giản nhưng nó cực kỳ quan trọng.

Ta quan sát thấy hai điều:

- Nếu bài toán gốc không bị chặn dưới, tức $p^* = -\infty$, ta phải có $d^* = -\infty$, tức là bài toán đối ngẫu Lagrange là *infeasible* (tức không có giá trị nào thoả mãn ràng buộc).
- Nếu hàm mục tiêu trong bài toán đối ngẫu không bị chặn trên, tức $d^* = +\infty$, chúng ta phải có $p^* = +\infty$, tức bài toán gốc là *infeasible*.

Giá trị $p^* - d^*$ được gọi là *optimal duality gap* (dịch thô là *khoảng cách đối ngẫu tối ưu*). Khoảng cách này luôn luôn là một số không âm.

Đôi khi có những bài toán (lồi hoặc không) rất khó giải, nhưng ít nhất nếu ta có thể tìm được $d^*$, ta có thể biết được chặn dưới của bài toán gốc. Việc tìm $d^*$ thường khả thi vì bài toán đối ngẫu luôn luôn là lồi.

### 25.3.2 Strong duality và Slater's constraint qualification

Nếu đẳng thức $p^* = d^*$ thoả mãn, *the optimal duality gap* bằng không, ta nói rằng *strong duality* xảy ra. Lúc này, việc giải bài toán đối ngẫu đã giúp ta tìm được *chính xác* giá trị tối ưu của bài toán gốc.

Thật không may, *strong duality* không thường xuyên xảy ra trong các bài toán tối ưu. Tuy nhiên, nếu bài toán gốc là lồi, tức có dạng

$$
\begin{aligned}
\mathbf{x} &= \arg\min_{\mathbf{x}} f_0(\mathbf{x}) \\
\text{thoả mãn:} \quad f_i(\mathbf{x}) &\le 0, \quad i = 1, 2, \dots, m \\
\mathbf{Ax} &= \mathbf{b}
\end{aligned} \tag{25.12}
$$

trong đó $f_0, f_1, \dots, f_m$ là các hàm lồi, chúng ta *thường* (không luôn luôn) có *strong duality*. Có rất nhiều nghiên cứu thiết lập các điều kiện, ngoài tính chất lồi, để *strong duality* xảy ra. Những điều kiện đó thường có tên là *constraint qualifications*.

Một trong các *constraint qualification* đơn giản nhất là *Slater's condition*.

<CalloutBox type="definition" title="Định nghĩa 25.1: Strictly feasible">

Một điểm *feasible* của bài toán (25.12) được gọi là *strictly feasible* nếu:

$$
f_i(\mathbf{x}) < 0, \quad i = 1, 2, \dots, m, \quad \mathbf{Ax} = \mathbf{b}
$$

</CalloutBox>

tức các dấu bằng trong các bất đẳng thức ràng buộc không xảy ra.

<CalloutBox type="theorem" title="Định lý 25.1: Slater">

Nếu tồn tại một điểm *strictly feasible* (bài toán gốc là lồi) thì *strong duality* xảy ra.

</CalloutBox>

Điều kiện khá đơn giản sẽ giúp ích cho nhiều bài toán tối ưu sau này.

**Chú ý:**

- *Strong duality* không thường xuyên xảy ra. Với các bài toán lồi, việc này xảy ra *thường xuyên hơn*. Tồn tại những bài toán lồi mà *strong duality* không xảy ra.
- Có những bài toán không lồi nhưng *strong duality* vẫn xảy ra. Ví dụ như bài toán trong <FigRef figs="25.1">Hình 25.1</FigRef> phía trên.

## 25.4 Các điều kiện tối ưu {#cac-dieu-kien-toi-uu}

### 25.4.1 Complementary slackness

Giả sử rằng *strong duality* xảy ra. Gọi $\mathbf{x}^*$ là một điểm *optimal* của bài toán gốc và $(\boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)$ là cặp điểm *optimal* của bài toán đối ngẫu. Ta có

$$
\begin{align}
f_0(\mathbf{x}^*) &= g(\boldsymbol{\lambda}^*, \boldsymbol{\nu}^*) \tag{25.13} \\
&= \inf_{\mathbf{x}} \left( f_0(\mathbf{x}) + \sum_{i=1}^{m} \lambda_i^* f_i(\mathbf{x}) + \sum_{j=1}^{p} \nu_j^* h_j(\mathbf{x}) \right) \tag{25.14} \\
&\le f_0(\mathbf{x}^*) + \sum_{i=1}^{m} \lambda_i^* f_i(\mathbf{x}^*) + \sum_{j=1}^{p} \nu_j^* h_j(\mathbf{x}^*) \tag{25.15} \\
&\le f_0(\mathbf{x}^*) \tag{25.16}
\end{align}
$$

Đẳng thức (25.13) xảy ra do *strong duality*. Đẳng thức (25.14) xảy ra do định nghĩa của hàm đối ngẫu. Bất đẳng thức (25.15) là hiển nhiên vì infimum của một hàm nhỏ hơn giá trị của hàm đó tại bất kỳ một điểm nào khác. Bất đẳng thức (25.16) xảy ra vì các ràng buộc $f_i(\mathbf{x}^*) \le 0, \lambda_i^* \ge 0, i = 1, 2, \dots, m$ và $h_j(\mathbf{x}^*) = 0$. Từ đây có thể thấy rằng dấu đẳng thức ở (25.15) và (25.16) phải đồng thời xảy ra. Và ta lại có thêm hai quan sát thú vị nữa:

- $\mathbf{x}^*$ chính là một điểm *optimal* của $g(\boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)$.
- Thú vị hơn, $\sum_{i=1}^{m} \lambda_i^* f_i(\mathbf{x}^*) = 0$. Vì $\lambda_i^* \ge 0, f_i \le 0$ nên mỗi phần tử $\lambda_i^* f_i(\mathbf{x}^*) \le 0$. Từ đó ta phải có $\lambda_i^* f_i(\mathbf{x}^*) = 0, \forall i = 1, 2, \dots, m$.

Điều kiện cuối cùng này được gọi là *complementary slackness*. Từ đây có thể suy ra

$$
\begin{align}
\lambda_i^* > 0 &\Rightarrow f_i(\mathbf{x}^*) = 0 \tag{25.17} \\
f_i(\mathbf{x}^*) < 0 &\Rightarrow \lambda_i^* = 0 \tag{25.18}
\end{align}
$$

Tức ta luôn có một trong hai giá trị này bằng $0$.

### 25.4.2 Các điều kiện tối ưu KKT

Ta vẫn giả sử rằng các hàm đang xét có đạo hàm và bài toán tối ưu không nhất thiết là lồi.

#### Điều kiện KKT cho bài toán *không* lồi

Giả sử rằng *strong duality* xảy ra. Gọi $\mathbf{x}^*$ và $(\boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)$ là *bất kỳ primal và dual optimal points*. Vì $\mathbf{x}^*$ tối ưu hàm khả vi $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)$, ta có đạo hàm của Lagrangian tại $\mathbf{x}^*$ phải bằng $0$.

Điều kiện Karush-Kuhn-Tucker (KKT) nói rằng $\mathbf{x}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*$ phải thoả mãn các điều kiện

$$
\begin{align}
f_i(\mathbf{x}^*) &\le 0, \quad i = 1, 2, \dots, m \tag{25.19} \\
h_j(\mathbf{x}^*) &= 0, \quad j = 1, 2, \dots, p \tag{25.20} \\
\lambda_i^* &\ge 0, \quad i = 1, 2, \dots, m \tag{25.21} \\
\lambda_i^* f_i(\mathbf{x}^*) &= 0, \quad i = 1, 2, \dots, m \tag{25.22} \\
\nabla_{\mathbf{x}} f_0(\mathbf{x}^*) + \sum_{i=1}^{m} \lambda_i^* \nabla_{\mathbf{x}} f_i(\mathbf{x}^*) + \sum_{j=1}^{p} \nu_j^* \nabla_{\mathbf{x}} h_j(\mathbf{x}^*) &= 0 \tag{25.23}
\end{align}
$$

Đây là *điều kiện cần* để $\mathbf{x}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*$ là nghiệm của *primal problem* và *dual problem*.

#### Các điều kiện KKT cho bài toán lồi

Với các bài toán lồi và *strong duality* xảy ra, các điều kiện KKT phía trên cũng là *điều kiện đủ*. Vậy với các bài toán lồi với hàm mục tiêu và hàm ràng buộc là khả vi, bất kỳ bộ $(\mathbf{x}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)$ nào thoả mãn các điều kiện KKT đều là *primal và dual optimal* của *primal problem* và *dual problem*.

<CalloutBox type="note" title="Cần nhớ">

*Với một bài toán lồi và điều kiện Slater thoả mãn (suy ra strong duality) thì các điều kiện KKT là các điều kiện cần và đủ của nghiệm.*

</CalloutBox>

Các điều kiện KKT rất quan trọng trong tối ưu. Trong một vài trường hợp đặc biệt (chúng ta sẽ thấy trong Phần Support Vector Machine), việc giải hệ (bất) phương trình các điều kiện KKT là khả thi. Rất nhiều các thuật toán tối ưu được xây dựng dựa trên việc giải hệ điều kiện KKT.

**Ví dụ:** *Equality constrained convex quadratic minimization.* Xét bài toán:

$$
\begin{aligned}
\mathbf{x} &= \arg\min_{\mathbf{x}} \frac{1}{2}\mathbf{x}^T\mathbf{Px} + \mathbf{q}^T\mathbf{x} + r \\
\text{thoả mãn:} \quad \mathbf{Ax} &= \mathbf{b}
\end{aligned} \tag{25.24}
$$

trong đó $\mathbf{P}$ là một ma trận nửa xác định dương. Lagrangian của bài toán này là

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\nu}) = \frac{1}{2}\mathbf{x}^T\mathbf{Px} + \mathbf{q}^T\mathbf{x} + r + \boldsymbol{\nu}^T(\mathbf{Ax} - \mathbf{b})
$$

Điều kiện KKT cho bài toán này là:

$$
\begin{align}
\mathbf{Ax}^* &= \mathbf{b} \tag{25.25} \\
\mathbf{Px}^* + \mathbf{q} + \mathbf{A}^T\boldsymbol{\nu}^* &= 0 \tag{25.26}
\end{align}
$$

Phương trình thứ hai chính là phương trình đạo hàm của Lagrangian tại $\mathbf{x}^*$ bằng $0$. Hệ phương trình này có thể được viết lại dưới dạng

$$
\begin{bmatrix} \mathbf{P} & \mathbf{A}^T \\ \mathbf{A} & \mathbf{0} \end{bmatrix} \begin{bmatrix} \mathbf{x}^* \\ \boldsymbol{\nu}^* \end{bmatrix} = \begin{bmatrix} -\mathbf{q} \\ \mathbf{b} \end{bmatrix}
$$

Đây là một phương trình tuyến tính đơn giản!

## 25.5 Tóm tắt {#tom-tat}

*Giả sử rằng các hàm số đều khả vi.*

- Các bài toán tối ưu với chỉ ràng buộc là đẳng thức có thể được giải quyết bằng phương pháp nhân tử Lagrange. Ta cũng có định nghĩa về Lagrangian. Điều kiện cần để một điểm là nghiệm của bài toán tối ưu là nó phải làm cho đạo hàm của Lagrangian bằng $0$.
- Với các bài toán tối ưu có thêm ràng buộc là bất đẳng thức (không nhất thiết là lồi), chúng ta có Lagrangian tổng quát và các biến Lagrange $\boldsymbol{\lambda}, \boldsymbol{\nu}$. Với các giá trị $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ cố định, ta có định nghĩa về **hàm đối ngẫu Lagrange** (Lagrange dual function) $g(\boldsymbol{\lambda}, \boldsymbol{\nu})$ được xác định là infimum của Lagrangian khi $\mathbf{x}$ thay đổi trên miền xác định của bài toán.
- *Feasible set* là tập con của *domain set* (*tập xác định*).
- Với mọi $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^*$.
- Hàm số $g(\boldsymbol{\lambda}, \boldsymbol{\nu})$ là *convex* bất kể bài toán tối ưu gốc có *convex* hay không. Hàm số này được gọi là *dual Lagrange function* hay *hàm đối ngẫu Lagrange*.
- Bài toán đi tìm giá trị lớn nhất của hàm đối ngẫu Lagrange với điều kiện $\boldsymbol{\lambda} \succeq 0$ được gọi là *bài toán đối ngẫu (dual problem)*. Bài toán này là **convex** bất kể bài toán gốc có *convex* hay không.
- Gọi giá trị tối ưu của bài toán đối ngẫu là $d^*$, ta có $d^* \le p^*$. Đây được gọi là *weak duality*.
- *Strong duality* xảy ra khi $d^* = p^*$. Thường thì *strong duality* không xảy ra, nhưng với các bài toán lồi thì *strong duality* thường (không luôn luôn) xảy ra.
- Nếu bài toán là lồi và điều kiện Slater thoả mãn, thì *strong duality* xảy ra.
- Nếu bài toán lồi và có *strong duality* thì nghiệm của bài toán thoả mãn các điều kiện KKT (điều kiện cần và đủ).
- Rất nhiều các bài toán tối ưu được giải quyết thông qua KKT conditions.
