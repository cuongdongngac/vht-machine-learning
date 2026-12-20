---
title: "Chương 2: Giải tích ma trận"
description: "Chương 2: Giải tích ma trận — đạo hàm hàm vô hướng, vector, quy tắc tích, chuỗi, bảng đạo hàm, kiểm tra đạo hàm."
---

# Chương 2: Giải tích ma trận

Trong chương này, nếu không nói gì thêm, chúng ta giả sử rằng các đạo hàm tồn tại. Tài liệu tham khảo chính của chương là Matrix calculus–Stanford (<https://goo.gl/BjTPLr>).

## 2.1 Đạo hàm của hàm trả về một số vô hướng {#dao-ham-vo-huong}

Đạo hàm bậc nhất (*first-order gradient*) hay viết gọn là đạo hàm (*gradient*) của một hàm số $f(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}$ theo $\mathbf{x}$ được định nghĩa là

$$\nabla_{\mathbf{x}}f(\mathbf{x}) \triangleq \begin{bmatrix}\dfrac{\partial f(\mathbf{x})}{\partial x_1} \\ \dfrac{\partial f(\mathbf{x})}{\partial x_2} \\ \vdots \\ \dfrac{\partial f(\mathbf{x})}{\partial x_n}\end{bmatrix} \in \mathbb{R}^n \tag{2.1}$$

trong đó $\dfrac{\partial f(\mathbf{x})}{\partial x_i}$ là *đạo hàm riêng* (*partial derivative*) của hàm số theo thành phần thứ $i$ của vector $\mathbf{x}$. Đạo hàm này được lấy khi tất cả các biến, ngoài $x_i$, được giả sử là hằng số. Nếu không có thêm biến nào khác, $\nabla_{\mathbf{x}}f(\mathbf{x})$ thường được viết gọn là $\nabla f(\mathbf{x})$. Đạo hàm của hàm số này là một vector có cùng chiều với vector đang được lấy đạo hàm. Tức nếu vector được viết ở dạng cột thì đạo hàm cũng phải được viết ở dạng cột.

Đạo hàm bậc hai (*second-order gradient*) của hàm số trên còn được gọi là Hessian và được định nghĩa như sau, với $\mathbb{S}^n$ là tập các ma trận vuông đối xứng bậc $n$.

$$\nabla^2f(\mathbf{x}) \triangleq \begin{bmatrix}\dfrac{\partial^2 f(\mathbf{x})}{\partial x_1\partial x_1} & \dfrac{\partial^2 f(\mathbf{x})}{\partial x_2\partial x_1} & \dots & \dfrac{\partial^2 f(\mathbf{x})}{\partial x_n\partial x_1} \\ \dfrac{\partial^2 f(\mathbf{x})}{\partial x_1\partial x_2} & \dfrac{\partial^2 f(\mathbf{x})}{\partial x_2\partial x_2} & \dots & \dfrac{\partial^2 f(\mathbf{x})}{\partial x_n\partial x_2} \\ \vdots & \vdots & \ddots & \vdots \\ \dfrac{\partial^2 f(\mathbf{x})}{\partial x_1\partial x_n} & \dfrac{\partial^2 f(\mathbf{x})}{\partial x_2\partial x_n} & \dots & \dfrac{\partial^2 f(\mathbf{x})}{\partial x_n\partial x_n}\end{bmatrix} \in \mathbb{S}^n \tag{2.2}$$

Đạo hàm của một hàm số $f(\mathbf{X}) : \mathbb{R}^{n\times m} \to \mathbb{R}$ **theo ma trận X** được định nghĩa là

$$\nabla f(\mathbf{X}) = \begin{bmatrix}\dfrac{\partial f(\mathbf{X})}{\partial x_{11}} & \dfrac{\partial f(\mathbf{X})}{\partial x_{12}} & \dots & \dfrac{\partial f(\mathbf{X})}{\partial x_{1m}} \\ \dfrac{\partial f(\mathbf{X})}{\partial x_{21}} & \dfrac{\partial f(\mathbf{X})}{\partial x_{22}} & \dots & \dfrac{\partial f(\mathbf{X})}{\partial x_{2m}} \\ \vdots & \vdots & \ddots & \vdots \\ \dfrac{\partial f(\mathbf{X})}{\partial x_{n1}} & \dfrac{\partial f(\mathbf{X})}{\partial x_{n2}} & \dots & \dfrac{\partial f(\mathbf{X})}{\partial x_{nm}}\end{bmatrix} \in \mathbb{R}^{n\times m} \tag{2.3}$$

<CalloutBox type="note" title="Chiều của đạo hàm">

Đạo hàm của hàm số $f : \mathbb{R}^{m\times n} \to \mathbb{R}$ là một ma trận trong $\mathbb{R}^{m\times n}$, $\forall m, n \in \mathbb{N}^*$.

</CalloutBox>

Cụ thể, để tính đạo hàm của một hàm $f : \mathbb{R}^{m\times n} \to \mathbb{R}$, ta tính đạo hàm riêng của hàm số đó theo từng thành phần của ma trận *khi toàn bộ các thành phần khác được giả sử là hằng số*. Tiếp theo, ta sắp xếp các đạo hàm riêng tính được theo đúng thứ tự trong ma trận.

**Ví dụ:** Xét hàm số $f : \mathbb{R}^2 \to \mathbb{R}$, $f(\mathbf{x}) = x_1^2 + 2x_1x_2 + \sin(x_1) + 2$.

Đạo hàm bậc nhất theo $\mathbf{x}$ của hàm số đó là

$$\nabla f(\mathbf{x}) = \begin{bmatrix}\dfrac{\partial f(\mathbf{x})}{\partial x_1} \\ \dfrac{\partial f(\mathbf{x})}{\partial x_2}\end{bmatrix} = \begin{bmatrix}2x_1 + 2x_2 + \cos(x_1) \\ 2x_1\end{bmatrix}$$

Đạo hàm bậc hai theo $\mathbf{x}$, hay Hessian là:

$$\nabla^2f(\mathbf{x}) = \begin{bmatrix}\dfrac{\partial^2 f(\mathbf{x})}{\partial x_1^2} & \dfrac{\partial^2 f(\mathbf{x})}{\partial x_1\partial x_2} \\ \dfrac{\partial^2 f(\mathbf{x})}{\partial x_2\partial x_1} & \dfrac{\partial^2 f(\mathbf{x})}{\partial x_2^2}\end{bmatrix} = \begin{bmatrix}2 - \sin(x_1) & 2 \\ 2 & 0\end{bmatrix}$$

Chú ý rằng Hessian luôn là một ma trận đối xứng.

## 2.2 Đạo hàm của hàm trả về một vector {#dao-ham-vector}

Những hàm số trả về một vector, hoặc gọn hơn hàm trả về vector được gọi là *vector-valued function* trong tiếng Anh.

Xét một hàm trả về vector với **đầu vào là một số thực** $v(x) : \mathbb{R} \to \mathbb{R}^n$:

$$v(x) = \begin{bmatrix}v_1(x) \\ v_2(x) \\ \vdots \\ v_n(x)\end{bmatrix} \tag{2.4}$$

Đạo hàm của hàm số này theo $x$ là một **vector hàng** như sau:

$$\nabla v(x) \triangleq \begin{bmatrix}\dfrac{\partial v_1(x)}{\partial x} & \dfrac{\partial v_2(x)}{\partial x} & \dots & \dfrac{\partial v_n(x)}{\partial x}\end{bmatrix} \tag{2.5}$$

Đạo hàm bậc hai của hàm số này có dạng

$$\nabla^2 v(x) \triangleq \begin{bmatrix}\dfrac{\partial^2 v_1(x)}{\partial x^2} & \dfrac{\partial^2 v_2(x)}{\partial x^2} & \dots & \dfrac{\partial^2 v_n(x)}{\partial x^2}\end{bmatrix} \tag{2.6}$$

**Ví dụ:** Cho một vector $\mathbf{a} \in \mathbb{R}^n$ và một hàm số *vector-valued* $v(x) = x\mathbf{a}$, đạo hàm bậc nhất và Hessian của nó lần lượt là

$$\nabla v(x) = \mathbf{a}^T, \quad \nabla^2 v(x) = \mathbf{0} \in \mathbb{R}^{1\times n} \tag{2.7}$$

Xét một hàm trả về vector với **đầu vào là một vector** $h(\mathbf{x}) : \mathbb{R}^k \to \mathbb{R}^n$, đạo hàm bậc nhất của nó là

$$\nabla h(\mathbf{x}) \triangleq \begin{bmatrix}\dfrac{\partial h_1(\mathbf{x})}{\partial x_1} & \dfrac{\partial h_2(\mathbf{x})}{\partial x_1} & \dots & \dfrac{\partial h_n(\mathbf{x})}{\partial x_1} \\ \dfrac{\partial h_1(\mathbf{x})}{\partial x_2} & \dfrac{\partial h_2(\mathbf{x})}{\partial x_2} & \dots & \dfrac{\partial h_n(\mathbf{x})}{\partial x_2} \\ \vdots & \vdots & \ddots & \vdots \\ \dfrac{\partial h_1(\mathbf{x})}{\partial x_k} & \dfrac{\partial h_2(\mathbf{x})}{\partial x_k} & \dots & \dfrac{\partial h_n(\mathbf{x})}{\partial x_k}\end{bmatrix} = \begin{bmatrix}\nabla h_1(\mathbf{x}) ~ \nabla h_2(\mathbf{x}) ~ \dots ~ \nabla h_n(\mathbf{x})\end{bmatrix} \in \mathbb{R}^{k\times n} \tag{2.8}$$

<CalloutBox type="note" badge="Lưu ý">

Nếu một hàm số $g : \mathbb{R}^m \to \mathbb{R}^n$, thì đạo hàm của nó là một ma trận thuộc $\mathbb{R}^{m\times n}$.

</CalloutBox>

Đạo hàm bậc hai của hàm số trên là một *mảng ba chiều*, chúng ta sẽ không nhắc đến ở đây.

Trước khi đến phần tính đạo hàm của các hàm số thường gặp, chúng ta cần biết hai tính chất quan trọng khá giống với đạo hàm của hàm một biến.

## 2.3 Tính chất quan trọng của đạo hàm {#tinh-chat-dao-ham}

### 2.3.1 Quy tắc tích (Product rule)

Để cho tổng quát, ta giả sử biến đầu vào là một ma trận. Giả sử rằng các hàm số có chiều phù hợp để các phép nhân thực hiện được. Ta có:

$$\nabla(f(\mathbf{X})^Tg(\mathbf{X})) = (\nabla f(\mathbf{X}))g(\mathbf{X}) + (\nabla g(\mathbf{X}))f(\mathbf{X}) \tag{2.9}$$

Biểu thức này giống như biểu thức chúng ta đã quen thuộc:

$$(f(x)g(x))' = f'(x)g(x) + g'(x)f(x)$$

Chú ý rằng với tích của vector và ma trận, ta không được sử dụng tính chất giao hoán.

### 2.3.2 Quy tắc chuỗi (Chain rule)

Khi có các hàm hợp thì

$$\nabla_{\mathbf{X}}g(f(\mathbf{X})) = (\nabla_{\mathbf{X}}f)^T(\nabla_fg) \tag{2.10}$$

Quy tắc này cũng giống với quy tắc trong hàm một biến:

$$(g(f(x)))' = f'(x)g'(f)$$

Một lưu ý nhỏ nhưng quan trọng khi làm việc với tích các ma trận là sự phù hợp về kích thước của các ma trận trong tích.

## 2.4 Đạo hàm của các hàm số thường gặp {#ham-so-thuong-gap}

### 2.4.1 $f(\mathbf{x}) = \mathbf{a}^T\mathbf{x}$

Giả sử $\mathbf{a}, \mathbf{x} \in \mathbb{R}^n$, ta viết lại $f(\mathbf{x}) = \mathbf{a}^T\mathbf{x} = a_1x_1 + a_2x_2 + \dots + a_nx_n$

Có thể nhận thấy rằng $\dfrac{\partial f(\mathbf{x})}{\partial x_i} = a_i, \forall i = 1, 2\dots, n$.

Vậy, $\nabla(\mathbf{a}^T\mathbf{x}) = [a_1 ~ a_2 ~ \dots ~ a_n]^T = \mathbf{a}$. Ngoài ra, vì $\mathbf{a}^T\mathbf{x} = \mathbf{x}^T\mathbf{a}$ nên $\nabla(\mathbf{x}^T\mathbf{a}) = \mathbf{a}$.

### 2.4.2 $f(\mathbf{x}) = \mathbf{Ax}$

Đây là một hàm trả về vector $f : \mathbb{R}^n \to \mathbb{R}^m$ với $\mathbf{x} \in \mathbb{R}^n$, $\mathbf{A} \in \mathbb{R}^{m\times n}$. Giả sử rằng $\mathbf{a}_i$ là **hàng** thứ $i$ của ma trận $\mathbf{A}$. Ta có

$$\mathbf{Ax} = \begin{bmatrix}\mathbf{a}_1\mathbf{x} \\ \mathbf{a}_2\mathbf{x} \\ \vdots \\ \mathbf{a}_m\mathbf{x}\end{bmatrix}$$

Theo định nghĩa (2.8), và công thức đạo hàm của $\mathbf{a}_i\mathbf{x}$, ta có thể suy ra

$$\nabla_{\mathbf{x}}(\mathbf{Ax}) = [\mathbf{a}_1^T ~ \mathbf{a}_2^T ~ \dots ~ \mathbf{a}_m^T] = \mathbf{A}^T \tag{2.11}$$

Từ đây ta có thể suy ra đạo hàm của hàm số $f(\mathbf{x}) = \mathbf{x} = \mathbf{Ix}$, với $\mathbf{I}$ là ma trận đơn vị, là

$$\nabla\mathbf{x} = \mathbf{I}$$

### 2.4.3 $f(\mathbf{x}) = \mathbf{x}^T\mathbf{Ax}$

với $\mathbf{x} \in \mathbb{R}^n$, $\mathbf{A} \in \mathbb{R}^{n\times n}$. Áp dụng quy tắc tích (2.9) ta có

$$\begin{aligned}\nabla f(\mathbf{x}) &= \nabla((\mathbf{x}^T)(\mathbf{Ax})) \\&= (\nabla(\mathbf{x}))\mathbf{Ax} + (\nabla(\mathbf{Ax}))\mathbf{x} \\&= \mathbf{IAx} + \mathbf{A}^T\mathbf{x} \\&= (\mathbf{A} + \mathbf{A}^T)\mathbf{x}\end{aligned} \tag{2.12}$$

Từ (2.12) và (2.11), ta có thể suy ra $\nabla^2\mathbf{x}^T\mathbf{Ax} = \mathbf{A}^T + \mathbf{A}$

Nếu $\mathbf{A}$ là một ma trận đối xứng, ta sẽ có $\nabla\mathbf{x}^T\mathbf{Ax} = 2\mathbf{Ax}, \nabla^2\mathbf{x}^T\mathbf{Ax} = 2\mathbf{A}$

Nếu $\mathbf{A}$ là ma trận đơn vị, tức $f(\mathbf{x}) = \mathbf{x}^T\mathbf{Ix} = \mathbf{x}^T\mathbf{x} = \lVert\mathbf{x}\rVert_2^2$, ta có

$$\nabla\lVert\mathbf{x}\rVert_2^2 = 2\mathbf{x}, \quad \nabla^2\lVert\mathbf{x}\rVert_2^2 = 2\mathbf{I} \tag{2.13}$$

### 2.4.4 $f(\mathbf{x}) = \lVert\mathbf{Ax} - \mathbf{b}\rVert_2^2$

Có hai cách tính đạo hàm của hàm số này:

**Cách 1:** Trước hết, biến đổi

$$\begin{aligned}f(\mathbf{x}) = \lVert\mathbf{Ax} - \mathbf{b}\rVert_2^2 &= (\mathbf{Ax} - \mathbf{b})^T(\mathbf{Ax} - \mathbf{b}) = (\mathbf{x}^T\mathbf{A}^T - \mathbf{b}^T)(\mathbf{Ax} - \mathbf{b}) \\&= \mathbf{x}^T\mathbf{A}^T\mathbf{Ax} - 2\mathbf{b}^T\mathbf{Ax} + \mathbf{b}^T\mathbf{b}\end{aligned}$$

Lấy đạo hàm cho từng số hạng rồi cộng lại ta có

$$\nabla\lVert\mathbf{Ax} - \mathbf{b}\rVert_2^2 = 2\mathbf{A}^T\mathbf{Ax} - 2\mathbf{A}^T\mathbf{b} = 2\mathbf{A}^T(\mathbf{Ax} - \mathbf{b})$$

**Cách 2:** Sử dụng $\nabla(\mathbf{Ax} - \mathbf{b}) = \mathbf{A}^T$ và $\nabla\lVert\mathbf{x}\rVert_2^2 = 2\mathbf{x}$ và quy tắc chuỗi (2.10), ta cũng sẽ thu được kết quả tương tự.

### 2.4.5 $f(\mathbf{x}) = \mathbf{a}^T\mathbf{x}\mathbf{x}^T\mathbf{b}$

Bằng cách viết lại $f(\mathbf{x}) = (\mathbf{a}^T\mathbf{x})(\mathbf{x}^T\mathbf{b})$, ta có thể dùng Quy tắc tích (2.9) và có kết quả

$$\nabla(\mathbf{a}^T\mathbf{x}\mathbf{x}^T\mathbf{b}) = \mathbf{ax}^T\mathbf{b} + \mathbf{ba}^T\mathbf{x} = \mathbf{ab}^T\mathbf{x} + \mathbf{ba}^T\mathbf{x} = (\mathbf{ab}^T + \mathbf{ba}^T)\mathbf{x},$$

ở đây ta đã sử dụng tính chất $\mathbf{y}^T\mathbf{z} = \mathbf{z}^T\mathbf{y}$.

### 2.4.6 $f(\mathbf{X}) = \text{trace}(\mathbf{AX})$

Giả sử $\mathbf{A} \in \mathbb{R}^{n\times m}$, $\mathbf{X} \in \mathbb{R}^{m\times n}$, và $\mathbf{B} = \mathbf{AX} \in \mathbb{R}^{n\times n}$. Theo định nghĩa của trace,

$$f(\mathbf{X}) = \text{trace}(\mathbf{AX}) = \text{trace}(\mathbf{B}) = \sum_{j=1}^n b_{jj} = \sum_{j=1}^n\sum_{i=1}^m a_{ji}x_{ij} \tag{2.14}$$

Từ đây ta thấy rằng $\dfrac{\partial f(\mathbf{X})}{\partial x_{ij}} = a_{ji}$. Sử dụng định nghĩa (2.3) ta được $\nabla_{\mathbf{X}}\text{trace}(\mathbf{AX}) = \mathbf{A}^T$.

<div id="bang-2-1">

**Bảng 2.1**: Bảng các đạo hàm cơ bản.

| $f(\mathbf{x})$ | $\nabla f(\mathbf{x})$ | $f(\mathbf{X})$ | $\nabla_{\mathbf{X}} f(\mathbf{X})$ |
|---|---|---|---|
| $\mathbf{x}$ | $\mathbf{I}$ | $\text{trace}(\mathbf{X})$ | $\mathbf{I}$ |
| $\mathbf{a}^T\mathbf{x}$ | $\mathbf{a}$ | $\text{trace}(\mathbf{A}^T\mathbf{X})$ | $\mathbf{A}$ |
| $\mathbf{x}^T\mathbf{Ax}$ | $(\mathbf{A} + \mathbf{A}^T)\mathbf{x}$ | $\text{trace}(\mathbf{X}^T\mathbf{AX})$ | $(\mathbf{A} + \mathbf{A}^T)\mathbf{X}$ |
| $\mathbf{x}^T\mathbf{x} = \lVert\mathbf{x}\rVert_2^2$ | $2\mathbf{x}$ | $\text{trace}(\mathbf{X}^T\mathbf{X}) = \lVert\mathbf{X}\rVert_F^2$ | $2\mathbf{X}$ |
| $\lVert\mathbf{Ax}-\mathbf{b}\rVert_2^2$ | $2\mathbf{A}^T(\mathbf{Ax}-\mathbf{b})$ | $\lVert\mathbf{AX}-\mathbf{B}\rVert_F^2$ | $2\mathbf{A}^T(\mathbf{AX}-\mathbf{B})$ |
| $\mathbf{a}^T\mathbf{x}^T\mathbf{x}\mathbf{b}$ | $2\mathbf{a}^T\mathbf{bx}$ | $\mathbf{a}^T\mathbf{Xb}$ | $\mathbf{ab}^T$ |
| $\mathbf{a}^T\mathbf{x}\mathbf{x}^T\mathbf{b}$ | $(\mathbf{ab}^T + \mathbf{ba}^T)\mathbf{x}$ | $\text{trace}(\mathbf{A}^T\mathbf{XB})$ | $\mathbf{AB}^T$ |

</div>

### 2.4.7 $f(\mathbf{X}) = \mathbf{a}^T\mathbf{Xb}$

Giả sử rằng $\mathbf{a} \in \mathbb{R}^m$, $\mathbf{X} \in \mathbb{R}^{m\times n}$, $\mathbf{b} \in \mathbb{R}^n$. Bạn đọc có thể chứng minh được

$$f(\mathbf{X}) = \sum_{i=1}^m\sum_{j=1}^n x_{ij}a_ib_j$$

Từ đó, sử dụng định nghĩa (2.3) ta sẽ có:

$$\nabla_{\mathbf{X}}(\mathbf{a}^T\mathbf{Xb}) = \begin{bmatrix}a_1b_1 & a_1b_2 & \dots & a_1b_n \\ a_2b_1 & a_2b_2 & \dots & a_2b_n \\ \dots & \dots & \ddots & \dots \\ a_mb_1 & a_mb_2 & \dots & a_mb_n\end{bmatrix} = \mathbf{ab}^T.$$

### 2.4.8 $f(\mathbf{X}) = \lVert\mathbf{X}\rVert_F^2$

Giả sử $\mathbf{X} \in \mathbb{R}^{n\times n}$, bằng cách viết lại $\lVert\mathbf{X}\rVert_F^2 = \sum_{i=1}^n\sum_{j=1}^n x_{ij}^2$, ta có thể suy ra $\dfrac{\partial f}{\partial x_{ij}} = 2x_{ij}$.

Và vì vậy, $\nabla\lVert\mathbf{X}\rVert_F^2 = 2\mathbf{X}$.

### 2.4.9 $f(\mathbf{X}) = \text{trace}(\mathbf{X}^T\mathbf{AX})$

Giả sử rằng $\mathbf{X} = [\mathbf{x}_1 ~ \mathbf{x}_2 ~ \dots ~ \mathbf{x}_n] \in \mathbb{R}^{m\times n}$, $\mathbf{A} \in \mathbb{R}^{m\times m}$. Bằng cách khai triển

$$\mathbf{X}^T\mathbf{AX} = \begin{bmatrix}\mathbf{x}_1^T \\ \mathbf{x}_2^T \\ \vdots \\ \mathbf{x}_n^T\end{bmatrix}\mathbf{A}[\mathbf{x}_1 ~ \mathbf{x}_2 ~ \dots ~ \mathbf{x}_n] = \begin{bmatrix}\mathbf{x}_1^T\mathbf{Ax}_1 & \mathbf{x}_1^T\mathbf{Ax}_2 & \dots & \mathbf{x}_1^T\mathbf{Ax}_n \\ \mathbf{x}_2^T\mathbf{Ax}_1 & \mathbf{x}_2^T\mathbf{Ax}_2 & \dots & \mathbf{x}_2^T\mathbf{Ax}_n \\ \dots & \dots & \ddots & \dots \\ \mathbf{x}_n^T\mathbf{Ax}_1 & \mathbf{x}_n^T\mathbf{Ax}_2 & \dots & \mathbf{x}_n^T\mathbf{Ax}_n\end{bmatrix}, \tag{2.15}$$

ta tính được $\text{trace}(\mathbf{X}^T\mathbf{AX}) = \sum_{i=1}^n \mathbf{x}_i^T\mathbf{Ax}_i$. Nhắc lại rằng $\nabla_{\mathbf{x}_i}\mathbf{x}_i^T\mathbf{Ax}_i = (\mathbf{A} + \mathbf{A}^T)\mathbf{x}_i$, ta có

$$\nabla_{\mathbf{X}}\text{trace}(\mathbf{X}^T\mathbf{AX}) = (\mathbf{A} + \mathbf{A}^T)[\mathbf{x}_1 ~ \mathbf{x}_2 ~ \dots ~ \mathbf{x}_n] = (\mathbf{A} + \mathbf{A}^T)\mathbf{X} \tag{2.16}$$

Bằng cách thay $\mathbf{A} = \mathbf{I}$, ta cũng thu được $\nabla_{\mathbf{X}}\text{trace}(\mathbf{X}^T\mathbf{X}) = \nabla_{\mathbf{X}}\lVert\mathbf{X}\rVert_F^2 = 2\mathbf{X}$.

### 2.4.10 $f(\mathbf{X}) = \lVert\mathbf{AX} - \mathbf{B}\rVert_F^2$

Bằng kỹ thuật hoàn toàn tương tự như đã làm trong mục 2.4.4, ta thu được

$$\nabla_{\mathbf{X}}\lVert\mathbf{AX} - \mathbf{B}\rVert_F^2 = 2\mathbf{A}^T(\mathbf{AX} - \mathbf{B})$$

## 2.5 Bảng các đạo hàm thường gặp {#bang-dao-ham}

[Bảng 2.1](#bang-2-1) bao gồm đạo hàm của các hàm số thường gặp với biến là vector hoặc ma trận.

## 2.6 Kiểm tra đạo hàm {#kiem-tra-dao-ham}

Việc tính đạo hàm của hàm nhiều biến thông thường khá phức tạp và rất dễ mắc lỗi. Trong thực nghiệm, có một cách để kiểm tra liệu đạo hàm tính được có chính xác không. Cách này dựa trên định nghĩa của đạo hàm cho hàm một biến.

### 2.6.1 Xấp xỉ đạo hàm của hàm một biến

Theo định nghĩa,

$$f'(x) = \lim_{\varepsilon\to 0}\frac{f(x + \varepsilon) - f(x)}{\varepsilon} \tag{2.17}$$

Một cách thường được sử dụng là lấy một giá trị $\varepsilon$ rất nhỏ, ví dụ $10^{-6}$, và sử dụng công thức

$$f'(x) \approx \frac{f(x + \varepsilon) - f(x - \varepsilon)}{2\varepsilon} \tag{2.18}$$

Cách tính này được gọi là *numerical gradient*. Biểu thức (2.18) được sử dụng rộng rãi hơn để tính *numerical gradient*. Có hai cách giải thích cho vấn đề này.

**Bằng giải tích**

Chúng ta cùng quay lại một chút với khai triển Taylor. Với $\varepsilon$ rất nhỏ, ta có hai xấp xỉ sau:

$$f(x + \varepsilon) \approx f(x) + f'(x)\varepsilon + \frac{f''(x)}{2}\varepsilon^2 + \frac{f^{(3)}(x)}{6}\varepsilon^3 + \dots \tag{2.19}$$

$$f(x - \varepsilon) \approx f(x) - f'(x)\varepsilon + \frac{f''(x)}{2}\varepsilon^2 - \frac{f^{(3)}(x)}{6}\varepsilon^3 + \dots \tag{2.20}$$

Từ đó ta có:

$$\frac{f(x + \varepsilon) - f(x)}{\varepsilon} \approx f'(x) + \frac{f''(x)}{2}\varepsilon + \dots = f'(x) + O(\varepsilon) \tag{2.21}$$

$$\frac{f(x + \varepsilon) - f(x - \varepsilon)}{2\varepsilon} \approx f'(x) + \frac{f^{(3)}(x)}{6}\varepsilon^2 + \dots = f'(x) + O(\varepsilon^2) \tag{2.22}$$

trong đó $O()$ là *Big O notation*.

<figure id="fig-2-1">
  <img src="/figures/ch02/fig-2-1.jpg" alt="Hình 2.1 Giải thích cách xấp xỉ đạo hàm bằng hình học">
  <figcaption><strong>Hình 2.1</strong> Giải thích cách xấp xỉ đạo hàm bằng hình học.</figcaption>
</figure>

Từ đó, nếu xấp xỉ đạo hàm bằng công thức (2.21) (xấp xỉ đạo hàm phải), sai số sẽ là $O(\varepsilon)$. Trong khi đó, nếu xấp xỉ đạo hàm bằng công thức (2.22) (xấp xỉ đạo hàm hai phía), sai số sẽ là $O(\varepsilon^2)$. Khi $\varepsilon$ rất nhỏ, $O(\varepsilon^2) \ll O(\varepsilon)$, tức cách đánh giá sử dụng công thức 2.22 có sai số nhỏ hơn, và vì vậy nó được sử dụng nhiều hơn.

Chúng ta cũng có thể giải thích điều này bằng hình học.

**Bằng hình học**

Quan sát <FigRef figs="2.1">Hình 2.1</FigRef>, vector màu đỏ là đạo hàm *chính xác* của hàm số tại điểm có hoành độ bằng $x_0$. Vector màu xanh lam và xanh lục lần lượt thể hiện cách xấp xỉ đạo hàm phía phải và phía trái. Vector màu nâu thể hiện cách xấp xỉ đạo hàm hai phía. Trong ba vector xấp xỉ đó, vector xấp xỉ hai phía màu nâu là gần với vector đỏ nhất nếu xét theo hướng.

Sự khác biệt giữa các cách xấp xỉ còn lớn hơn nữa nếu tại điểm $x$, hàm số bị *bẻ cong mạnh* hơn. Khi đó, xấp xỉ trái và phải sẽ khác nhau rất nhiều. Xấp xỉ hai bên sẽ *ổn định hơn*.

Từ đó ta thấy rằng xấp xỉ đạo hàm hai phía là xấp xỉ tốt hơn.

### 2.6.2 Xấp xỉ đạo hàm của hàm nhiều biến

Với hàm nhiều biến, công thức (2.22) được áp dụng cho từng biến khi các biến khác cố định. Cụ thể, ta sử dụng định nghĩa của hàm số nhận đầu vào là một ma trận như công thức (2.3). Mỗi thành phần của ma trận kết quả là đạo hàm của hàm số tại thành phần đó khi ta coi các thành phần còn lại cố định. Chúng ta sẽ thấy rõ điều này hơn ở cách lập trình so sánh hai cách tính đạo hàm ngay phía dưới.

Cách tính xấp xỉ đạo hàm theo phương pháp *numerical* thường cho giá trị khá chính xác. Tuy nhiên, cách này không được sử dụng để tính đạo hàm vì độ phức tạp quá cao so với cách tính trực tiếp. Tại mỗi thành phần, ta cần tính giá trị của hàm số tại phía trái và phía phải, như vậy sẽ không khả thi với các ma trận lớn. Khi so sánh đạo hàm *numerical* này với đạo hàm tính theo công thức, người ta thường giảm số chiều dữ liệu và giảm số điểm dữ liệu để thuận tiện cho tính toán. Nếu công thức đạo hàm ta tính được là chính xác, nó sẽ rất gần với đạo hàm *numerical*.

Đoạn Code 2.1 giúp kiểm tra đạo hàm của một hàm số khả vi $f : \mathbb{R}^{m\times n} \to \mathbb{R}$, có kèm theo hai ví dụ. Để sử dụng hàm kiểm tra `check_grad` này, ta cần viết hai hàm. Hàm thứ nhất là hàm `fn(X)` tính giá trị của hàm số tại `X`. Hàm thứ hai là hàm `gr(X)` tính giá trị của đạo hàm mà ta cần kiểm tra.

```python
from __future__ import print_function
import numpy as np
def check_grad(fn, gr, X):
    X_flat   = X.reshape(-1) # convert X to an 1d array -> 1 for loop needed
    shape_X  = X.shape # original shape of X
    num_grad = np.zeros_like(X) # numerical grad, shape = shape of X
    grad_flat = np.zeros_like(X_flat) # 1d version of grad
    eps      = 1e-6 # a small number, 1e-10 -> 1e-6 is usually good
    numElems = X_flat.shape[0] # number of elements in X
    # calculate numerical gradient
    for i in range(numElems): # iterate over all elements of X
        Xp_flat     = X_flat.copy()
        Xn_flat     = X_flat.copy()
        Xp_flat[i] += eps
        Xn_flat[i] -= eps
        Xp          = Xp_flat.reshape(shape_X)
        Xn          = Xn_flat.reshape(shape_X)
        grad_flat[i] = (fn(Xp) - fn(Xn))/(2*eps)
    num_grad = grad_flat.reshape(shape_X)
    diff = np.linalg.norm(num_grad - gr(X))
    print('Difference between two methods should be small:', diff)
# ==== check if grad(trace(A*X)) == A^T ====
m, n = 10, 20
A = np.random.rand(m, n)
X = np.random.rand(n, m)
def fn1(X):
    return np.trace(A.dot(X))
def gr1(X):
    return A.T
check_grad(fn1, gr1, X)
# ==== check if grad(x^T*A*x) == (A + A^T)*x ====
A = np.random.rand(m, m)
x = np.random.rand(m, 1)
def fn2(x):
    return x.T.dot(A).dot(x)
def gr2(x):
    return (A + A.T).dot(x)
check_grad(fn2, gr2, x)
```

**Code 2.1**: Kiểm tra đạo hàm bằng phương pháp numerical.

Kết quả:

```text
Difference between two methods should be small: 2.02303323394e-08
Difference between two methods should be small: 2.10853872281e-09
```

Kết quả cho thấy sự khác nhau giữa Frobenius norm (mặc định của `np.linalg.norm`) của kết quả của hai cách tính là rất nhỏ. Sau khi chạy lại đoạn code với các giá trị $m, n$ khác nhau và biến $X$ khác nhau, nếu sự khác nhau vẫn là nhỏ, ta có thể tự tin rằng đạo hàm mà ta tính được là chính xác.

Bạn đọc có thể tự kiểm tra lại các công thức trong [Bảng 2.1](#bang-2-1) theo phương pháp này.
