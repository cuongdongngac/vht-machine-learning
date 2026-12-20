---
title: "Chương 30: Phương pháp nhân tử Lagrange"
description: "Chương 30 (Phụ lục A): Phương pháp nhân tử Lagrange — giải bài toán tối ưu có ràng buộc phương trình bằng hàm hỗ trợ Lagrangian và các ví dụ minh hoạ, bao gồm chuẩn l2 của ma trận."
---

# Chương 30: Phương pháp nhân tử Lagrange

*Trong bản sách gốc, nội dung này được trình bày ở **Phụ lục A** với các công thức đánh số (A.1)–(A.11).*

## Phương pháp nhân tử Lagrange {#phuong-phap-nhan-tu-lagrange}

Việc tối thiểu (tối đa) một hàm số một biến liên tục, khả vi, với tập xác định là một tập mở[^1] thường được thực hiện dựa trên việc giải phương trình đạo hàm của hàm số đó. Gọi hàm số đó là $f(x) : \mathbb{R} \to \mathbb{R}$, giá trị nhỏ nhất hoặc lớn nhất nếu có của nó thường được tìm bằng cách giải phương trình $f'(x) = 0$. Chú ý rằng điều ngược lại không đúng, tức một điểm thoả mãn đạo hàm bằng không chưa chắc đã làm cho hàm số đạt giá trị nhỏ nhất hoặc lớn nhất. Ví dụ hàm $f(x) = x^3$ có $0$ là một điểm dừng nhưng không phải là điểm cực trị. Với hàm nhiều biến, ta cũng có thể áp dụng quan sát này. Tức chúng ta cần đi tìm nghiệm của phương trình đạo hàm *theo mỗi biến* bằng không.

Cách làm trên đây được áp dụng vào các bài toán tối ưu không ràng buộc, tức không có điều kiện nào của biến $\mathbf{X}$. Với bài toán mà ràng buộc là một phương trình:

$$
\begin{aligned}
\mathbf{x} &= \arg\min_{\mathbf{x}} f_0(\mathbf{x}) \\
\text{thoả mãn:} \qquad f_1(\mathbf{x}) &= 0
\end{aligned}
\tag{A.1}
$$

ta cũng có một phương pháp để đưa nó về bài toán không ràng buộc. Phương pháp này có tên là phương pháp nhân tử Lagrange.

Xét hàm số $\mathcal{L}(\mathbf{x}, \lambda) = f_0(\mathbf{x}) + \lambda f_1(\mathbf{x})$ với biến $\lambda$ được gọi là *nhân tử Lagrange (Lagrange multiplier)*. Hàm số $\mathcal{L}(\mathbf{x}, \lambda)$ được gọi là *hàm hỗ trợ (auxiliary function)*, hay *the Lagrangian*. Người ta đã chứng minh được rằng, điểm *optimal value* của bài toán (A.1) thoả mãn điều kiện $\nabla_{\mathbf{x}, \lambda}\mathcal{L}(\mathbf{x}, \lambda) = \mathbf{0}$. Điều này tương đương với:

$$
\begin{align}
\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) &= \nabla_{\mathbf{x}} f_0(\mathbf{x}) + \lambda\nabla_{\mathbf{x}} f_1(\mathbf{x}) = 0 \tag{A.2} \\
\nabla_{\lambda}\mathcal{L}(\mathbf{x}, \lambda) &= f_1(\mathbf{x}) = 0 \tag{A.3}
\end{align}
$$

Để ý rằng điều kiện thứ hai chính là ràng buộc trong bài toán (A.1).

Việc giải hệ phương trình (A.2) - (A.3), trong nhiều trường hợp, đơn giản hơn việc trực tiếp đi tìm nghiệm của bài toán (A.1).

## Ví dụ 1 {#vi-du-1}

Tìm giá trị lớn nhất và nhỏ nhất của hàm số $f_0(x, y) = x + y$, biết rằng $x, y$ thoả mãn điều kiện $f_1(x, y) = x^2 + y^2 = 2$.

***Lời giải:*** Điều kiện ràng buộc có thể được viết lại dưới dạng $x^2 + y^2 - 2 = 0$. *Lagrangian* của bài toán này là: $\mathcal{L}(x, y, \lambda) = x + y + \lambda(x^2 + y^2 - 2)$. Các điểm cực trị của hàm số Lagrange phải thoả mãn điều kiện

$$
\nabla_{x,y,\lambda}\mathcal{L}(x, y, \lambda) = 0 \Leftrightarrow \begin{cases}
1 + 2\lambda x = 0 \\
1 + 2\lambda y = 0 \\
x^2 + y^2 = 2
\end{cases}
\tag{A.4}
$$

Từ hai phương trình đầu của (A.4) ta suy ra $x = y = \frac{-1}{2\lambda}$. Thay vào phương trình cuối ta sẽ có $\lambda^2 = \frac{1}{4} \Rightarrow \lambda = \pm\frac{1}{2}$. Vậy ta được 2 cặp nghiệm $(x, y) \in \{(1, 1), (-1, -1)\}$. Bằng cách thay các giá trị này vào hàm mục tiêu, ta tìm được giá trị nhỏ nhất và lớn nhất của bài toán.

## Ví dụ 2: ℓ₂ norm của ma trận {#vi-du-2-l2-norm-cua-ma-tran}

Chúng ta đã quen thuộc với $\ell_2$ norm của một vector $\mathbf{x} : \lVert\mathbf{x}\rVert_2 = \sqrt{\mathbf{x}^T\mathbf{x}}$. Dựa trên $\ell_2$ norm của vector, $\ell_2$ norm của một ma trận $\mathbf{A} \in \mathbb{R}^{m\times n}$ được ký hiệu là $\lVert\mathbf{A}\rVert_2$ và được định nghĩa như sau:

$$
\lVert\mathbf{A}\rVert_2 = \max \frac{\lVert\mathbf{Ax}\rVert_2}{\lVert\mathbf{x}\rVert_2} = \max \sqrt{\frac{\mathbf{x}^T\mathbf{A}^T\mathbf{Ax}}{\mathbf{x}^T\mathbf{x}}}, \text{ với } \mathbf{x} \in \mathbb{R}^n
\tag{A.5}
$$

Bài toán tối ưu này tương đương với:

$$
\begin{gathered}
\max \left(\mathbf{x}^T\mathbf{A}^T\mathbf{Ax}\right) \\
\text{thoả mãn: } \mathbf{x}^T\mathbf{x} = 1
\end{gathered}
\tag{A.6}
$$

*Lagrangian* của bài toán này là

$$
\mathcal{L}(\mathbf{x}, \lambda) = \mathbf{x}^T\mathbf{A}^T\mathbf{Ax} + \lambda(1 - \mathbf{x}^T\mathbf{x})
\tag{A.7}
$$

Các điểm cực trị của hàm số Lagrange phải thoả mãn

$$
\begin{align}
\nabla_{\mathbf{x}}\mathcal{L} &= 2\mathbf{A}^T\mathbf{Ax} - 2\lambda\mathbf{x} = \mathbf{0} \tag{A.8} \\
\nabla_{\lambda}\mathcal{L} &= 1 - \mathbf{x}^T\mathbf{x} = 0 \tag{A.9}
\end{align}
$$

Từ (A.8) ta có $\mathbf{A}^T\mathbf{Ax} = \lambda\mathbf{x}$. Vậy $\mathbf{x}$ phải là một vector riêng của $\mathbf{A}^T\mathbf{A}$ và $\lambda$ chính là trị riêng tương ứng. Nhân cả hai vế của biểu thức này với $\mathbf{x}^T$ vào bên trái và sử dụng (A.9), ta thu được

$$
\mathbf{x}^T\mathbf{A}^T\mathbf{Ax} = \lambda\mathbf{x}^T\mathbf{x} = \lambda
\tag{A.10}
$$

Từ đó suy ra $\lVert\mathbf{Ax}\rVert_2$ đạt giá trị lớn nhất khi $\lambda$ đạt giá trị lớn nhất. Nói cách khác, $\lambda$ phải là trị riêng lớn nhất của $\mathbf{A}^T\mathbf{A}$. Vậy, $\lVert\mathbf{A}\rVert_2 = \lambda_{\max}(\mathbf{A}^T\mathbf{A})$.

Các trị riêng của $\mathbf{A}^T\mathbf{A}$ còn được gọi là *singular value* của $\mathbf{A}$. Tóm lại, $\ell_2$ norm của một ma trận là singular value lớn nhất của ma trận đó.

Hoàn toàn tương tự, nghiệm của bài toán

$$
\min_{\lVert\mathbf{x}\rVert \le 1} \lVert\mathbf{Ax}\rVert_2
\tag{A.11}
$$

chính là một vector riêng ứng với singular value nhỏ nhất của $\mathbf{A}$.

[^1]: Xem thêm: *Open sets, closed sets and sequences of real numbers* (<https://goo.gl/AgKhCn>).
