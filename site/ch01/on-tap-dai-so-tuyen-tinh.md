---
title: "Chương 1: Ôn tập Đại số tuyến tính"
description: "Chương 1: Ôn tập Đại số tuyến tính — vector, ma trận, định thức, hạng, trị riêng, chéo hoá, ma trận xác định dương, chuẩn."
---

# Chương 1: Ôn tập Đại số tuyến tính

Trong mục này, chúng ta sẽ ôn tập lại các khái niệm cơ bản nhất trong đại số tuyến tính.

## 1.1 Lưu ý về ký hiệu {#luu-y-ky-hieu}

Trong các bài viết của tôi, các số vô hướng được biểu diễn bởi các chữ cái viết ở dạng in nghiêng, có thể viết hoa, ví dụ $x_1, N, y, k$. Các vector được biểu diễn bằng các chữ cái thường in đậm, ví dụ $\mathbf{y}, \mathbf{x}_1$. Nếu không giải thích gì thêm, các vector được mặc định hiểu là các vector cột. Các ma trận được biểu diễn bởi các chữ viết hoa in đậm, ví dụ $\mathbf{X}, \mathbf{Y}, \mathbf{W}$.

Đối với vector, $\mathbf{x} = [x_1, x_2, \dots, x_n]$ được hiểu là một vector hàng, và $\mathbf{x} = [x_1; x_2; \dots; x_n]$ được hiểu là vector cột. Chú ý sự khác nhau giữa dấu phẩy (,) và dấu chấm phẩy (;). Đây chính là ký hiệu được Matlab sử dụng. Nếu không giải thích gì thêm, một chữ cái viết thường in đậm được hiểu là một vector cột.

Tương tự, trong ma trận, $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_n]$ được hiểu là các vector cột $\mathbf{x}_j$ được đặt cạnh nhau theo thứ tự từ trái qua phải để tạo ra ma trận $\mathbf{X}$. Trong khi $\mathbf{X} = [\mathbf{x}_1; \mathbf{x}_2; \dots; \mathbf{x}_m]$ được hiểu là các vector $\mathbf{x}_i$ được đặt chồng lên nhau theo thứ tự từ trên xuống dưới để tạo ra ma trận $\mathbf{X}$. Các vector được ngầm hiểu là có kích thước phù hợp để có thể xếp cạnh hoặc xếp chồng lên nhau. Phần tử ở hàng thứ $i$, cột thứ $j$ được ký hiệu là $x_{ij}$.

Cho một ma trận $\mathbf{W}$, nếu không giải thích gì thêm, chúng ta hiểu rằng $\mathbf{w}_i$ là **vector cột** thứ $i$ của ma trận đó. Chú ý sự tương ứng giữa ký tự viết hoa và viết thường.

## 1.2 Chuyển vị và Hermitian {#chuyen-vi-hermitian}

Một toán tử quan trọng của ma trận hay vector là toán tử *chuyển vị* (*transpose*).

Cho $\mathbf{A} \in \mathbb{R}^{m\times n}$, ta nói $\mathbf{B} \in \mathbb{R}^{n\times m}$ là chuyển vị của $\mathbf{A}$ nếu $b_{ij} = a_{ji}, \forall 1 \leq i \leq n, 1 \leq j \leq m$.

Một cách ngắn gọn, chuyển vị của một ma trận là một ma trận nhận được từ ma trận cũ thông qua phép phản xạ gương qua đường chéo chính của ma trận ban đầu. Toán tử chuyển vị thường được ký hiệu bởi chữ $T$, $t$ hoặc ký tự $\top$. Trong cuốn sách này, chúng ta sẽ sử dụng chữ cái $T$. Ví dụ, chuyển vị của một vector $\mathbf{x}$ được ký hiệu là $\mathbf{x}^T$; chuyển vị của một ma trận $\mathbf{A}$ được ký hiệu là $\mathbf{A}^T$. Cụ thể:

$$\mathbf{x} = \begin{bmatrix}x_1 \\ x_2 \\ \vdots \\ x_m\end{bmatrix} \Rightarrow \mathbf{x}^T = [x_1 ~ x_2 ~ \dots ~ x_m]; ~ \mathbf{A} = \begin{bmatrix}a_{11} & a_{12} & \dots & a_{1n} \\ a_{21} & a_{22} & \dots & a_{2n} \\ \vdots & \vdots & \ddots & \vdots \\ a_{m1} & a_{m2} & \dots & a_{mn}\end{bmatrix} \Rightarrow \mathbf{A}^T = \begin{bmatrix}a_{11} & a_{21} & \dots & a_{m1} \\ a_{12} & a_{22} & \dots & a_{m2} \\ \vdots & \vdots & \ddots & \vdots \\ a_{1n} & a_{2n} & \dots & a_{mn}\end{bmatrix}$$

Nếu $\mathbf{A} \in \mathbb{R}^{m\times n}$ thì $\mathbf{A}^T \in \mathbb{R}^{n\times m}$. Nếu $\mathbf{A}^T = \mathbf{A}$, ta nói $\mathbf{A}$ là một ma trận *đối xứng* (*symmetric matrix*).

Trong trường hợp vector hay ma trận có các phần tử là số phức, việc lấy chuyển vị thường đi kèm với việc lấy liên hợp phức. Tức là ngoài việc đổi vị trí của các phần tử, ta còn lấy liên hợp phức của các phần tử đó. Tên gọi của phép toán chuyển vị và lấy liên hợp này còn được gọi là *chuyển vị liên hợp* (*conjugate transpose*), và thường được ký hiệu bằng chữ $H$ thay cho chữ $T$. Chuyển vị liên hợp của một ma trận $\mathbf{A}$ được ký hiệu là $\mathbf{A}^H$ (cũng được đọc là A *Hermitian*).

Cho $\mathbf{A} \in \mathbb{C}^{m\times n}$, ta nói $\mathbf{B} \in \mathbb{C}^{n\times m}$ là chuyển vị liên hợp của $\mathbf{A}$ nếu $b_{ij} = \bar{a}_{ji}, \forall 1 \leq i \leq n, 1 \leq j \leq m$, trong đó $\bar{a}$ là liên hiệp phức của $a$.

Ví dụ:

$$\mathbf{A} = \begin{bmatrix}1+2i & 3-4i \\ i & 2\end{bmatrix} \Rightarrow \mathbf{A}^H = \begin{bmatrix}1-2i & -i \\ 3+4i & 2\end{bmatrix}; ~ \mathbf{x} = \begin{bmatrix}2+3i \\ 2i\end{bmatrix} \Rightarrow \mathbf{x}^H = [2-3i ~ -2i] \tag{1.1}$$

Nếu $\mathbf{A}, \mathbf{x}$ là các ma trận và vector thực thì $\mathbf{A}^H = \mathbf{A}^T, \mathbf{x}^H = \mathbf{x}^T$. Nếu $\mathbf{A}^H = \mathbf{A}$, ta nói ma trận đó là *Hermitian*.

## 1.3 Phép nhân hai ma trận {#nhan-hai-ma-tran}

Phép nhân hai ma trận $\mathbf{A} \in \mathbb{R}^{m \times n}$ và $\mathbf{B} \in \mathbb{R}^{n \times p}$ cho kết quả là một ma trận $\mathbf{C} = \mathbf{AB} \in \mathbb{R}^{m \times p}$ với mỗi phần tử được xác định bằng công thức:

$$c_{ij} = \sum_{k=1}^n a_{ik}b_{kj} \tag{1.2}$$

Chú ý rằng số cột của ma trận bên trái phải bằng số hàng của ma trận bên phải. Một vài tính chất:

1. Nhìn chung:

$$\mathbf{AB} \neq \mathbf{BA}$$

tức là giao hoán không đúng với phép nhân ma trận. Tuy nhiên, phép kết hợp và phép phân phối vẫn được áp dụng: $\mathbf{ABC} = \mathbf{A}(\mathbf{BC}) = (\mathbf{AB})\mathbf{C}$, $\mathbf{A}(\mathbf{B} + \mathbf{C}) = \mathbf{AB} + \mathbf{AC}$.

2. $(\mathbf{AB})^T = \mathbf{B}^T\mathbf{A}^T$, $(\mathbf{AB})^H = \mathbf{B}^H\mathbf{A}^H$.

3. Tích vô hướng của hai vector cùng chiều là một số thực (hoặc phức): $\mathbf{x}^T\mathbf{y}, \mathbf{x}^H\mathbf{y} \in \mathbb{R}$ (hoặc $\mathbb{C}$).

4. Tích của một ma trận $\mathbf{A} \in \mathbb{R}^{m \times n}$ với một vector $\mathbf{x} \in \mathbb{R}^n$ là một vector $\mathbf{Ax} \in \mathbb{R}^m$:

$$(\mathbf{Ax})_i = \sum_{j=1}^n a_{ij}x_j \tag{1.3}$$

tức là, mỗi phần tử của vector kết quả là tích vô hướng của vector hàng tương ứng của $\mathbf{A}$ với vector $\mathbf{x}$.

Để ý rằng, tích vô hướng của hai vector có cùng số phần tử có thể được viết dưới dạng tích của một vector hàng với một vector cột:

$$\mathbf{x}^T\mathbf{y} = \mathbf{y}^T\mathbf{x} = \sum_{i=1}^n x_iy_i \tag{1.4}$$

Chú ý, $\mathbf{x}^H\mathbf{y} = (\mathbf{y}^H\mathbf{x})^H$. Chúng bằng nhau khi và chỉ khi chúng là các số thực. Dễ thấy rằng $\mathbf{x}^H\mathbf{x} \geq 0, \forall\mathbf{x} \in \mathbb{C}^n$.

Ngoài ra:

$$\mathbf{Ax} = \mathbf{b}, ~ b_i = \mathbf{A}_{i,:}\mathbf{x} \tag{1.5}$$

với $\mathbf{A}_{i,:}$ là vector hàng thứ $i$ của $\mathbf{A}$.

Bên cạnh phép nhân ma trận thông thường, còn một phép nhân khác được gọi là *Hadamard* (hay *element-wise*) hay được sử dụng khi các phép nhân được thực hiện trên từng phần tử. Giả sử có hai ma trận **cùng kích thước** $\mathbf{A}, \mathbf{B}$, tích *Hadamard* $\mathbf{C} = \mathbf{A} \odot \mathbf{B}$ cũng có cùng kích thước với mỗi phần tử là tích các phần tử tương ứng:

$$c_{ij} = a_{ij}b_{ij} \tag{1.6}$$

## 1.4 Ma trận đơn vị và ma trận nghịch đảo {#don-vi-nghich-dao}

### 1.4.1 Ma trận đơn vị

*Đường chéo chính* của một ma trận là tập hợp các điểm $a_{ii}$ (hàng $i$, cột $i$) với $p = \min\{m, n\}$.

Một ma trận đơn vị bậc $n$ (*identity matrix*), ký hiệu là $\mathbf{I}$ hoặc $\mathbf{I}_n$, là một ma trận vuông mà tất cả các phần tử trên đường chéo chính đều bằng 1, các phần tử còn lại đều bằng 0. Ví dụ:

$$\mathbf{I}_3 = \begin{bmatrix}1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1\end{bmatrix} \quad \mathbf{I}_4 = \begin{bmatrix}1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1\end{bmatrix} \tag{1.7}$$

Ma trận đơn vị có các tính chất quan trọng: $\mathbf{AI} = \mathbf{A}$, $\mathbf{IB} = \mathbf{B}$. Ngoài ra, $\mathbf{I}_n\mathbf{x} = \mathbf{x}, \forall\mathbf{x} \in \mathbb{R}^n$.

### 1.4.2 Ma trận khả nghịch

Một ma trận vuông $\mathbf{A}$ bậc $n$ được gọi là khả nghịch (*invertible, nonsingular* hoặc *nondegenerate*) nếu tồn tại một ma trận vuông $\mathbf{B}$ cùng bậc sao cho $\mathbf{AB} = \mathbf{BA} = \mathbf{I}$. Nếu tồn tại, ma trận $\mathbf{B}$ là duy nhất và được ký hiệu là $\mathbf{A}^{-1}$. Ma trận $\mathbf{A}^{-1}$ được gọi là ma trận nghịch đảo (*inverse matrix*) của $\mathbf{A}$.

Ngược lại, nếu không tồn tại ma trận nghịch đảo, ma trận đó được gọi là không khả nghịch (*singular* hoặc *degenerate*).

Nếu $\mathbf{A}$ là một ma trận khả nghịch thì:

$$(\mathbf{A}^{-1})^{-1} = \mathbf{A} \tag{1.8}$$

Việc nhân cả hai vế của một phương trình $\mathbf{Ax} = \mathbf{b}$ với $\mathbf{A}^{-1}$ cho nghiệm $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$:

$$\mathbf{Ax} = \mathbf{b} \Leftrightarrow \mathbf{A}^{-1}\mathbf{Ax} = \mathbf{A}^{-1}\mathbf{b} \Leftrightarrow \mathbf{x} = \mathbf{A}^{-1}\mathbf{b} \tag{1.9}$$

Chú ý rằng $(\mathbf{AB})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$.

## 1.5 Một vài ma trận đặc biệt khác {#ma-tran-dac-biet}

### 1.5.1 Ma trận đường chéo

*Ma trận đường chéo* (*diagonal matrix*) là ma trận mà tất cả các phần tử ngoài đường chéo chính đều bằng 0. Ví dụ $[1]$, $\begin{bmatrix}2 & 0 \\ 0 & 0\end{bmatrix}$, $\begin{bmatrix}1 & 0 & 0 \\ 0 & 2 & 0\end{bmatrix}$, $\begin{bmatrix}-1 & 0 \\ 0 & 2 \\ 0 & 0\end{bmatrix}$.

Với các ma trận đường chéo vuông, thay vì viết cả ma trận, ta có thể chỉ liệt kê các thành phần trên đường chéo. Ví dụ, một ma trận đường chéo vuông $\mathbf{A} \in \mathbb{R}^{m \times m}$ có thể được ký hiệu là $\operatorname{diag}(a_{11}, a_{22}, \dots, a_{mm})$ với $a_{ii}$ là phần tử hàng thứ $i$, cột thứ $i$ của ma trận $\mathbf{A}$.

Tích, tổng của hai ma trận đường chéo vuông cùng bậc là một ma trận đường chéo. Một ma trận đường chéo vuông là khả nghịch nếu và chỉ nếu mọi phần tử trên đường chéo chính là khác không. Nghịch đảo của một ma trận đường chéo khả nghịch cũng là một ma trận đường chéo. Cụ thể hơn, $(\operatorname{diag}(a_1, a_2, \dots, a_n))^{-1} = \operatorname{diag}(a_1^{-1}, a_2^{-1}, \dots, a_n^{-1})$.

### 1.5.2 Ma trận tam giác

Một ma trận vuông được gọi là *ma trận tam giác trên* (*upper triangular matrix*) nếu tất cả các thành phần *nằm phía dưới đường chéo chính bằng 0*. Tương tự, một ma trận vuông được gọi là *ma trận tam giác dưới* (*lower triangular matrix*) nếu tất cả các thành phần *nằm phía trên đường chéo chính bằng 0*.

Các hệ phương trình tuyến tính mà ma trận hệ số có dạng tam giác thường được quan tâm vì chúng có thể được giải với chi phí tính toán thấp (*low computational cost*). Xét hệ:

$$\left\{\begin{aligned}a_{11}x_1 + a_{12}x_2 + \dots + a_{1,n-1}x_{n-1} + a_{1n}x_n &= b_1 \\a_{22}x_2 + \dots + a_{2,n-1}x_{n-1} + a_{2n}x_n &= b_2 \\\dots \qquad \dots \qquad \dots \qquad \dots & \\a_{n-1,n-1}x_{n-1} + a_{n-1,n}x_n &= b_{n-1} \\a_{nn}x_n &= b_n\end{aligned}\right. \tag{1.10}$$

Hệ này có thể được viết gọn dưới dạng $\mathbf{Ax} = \mathbf{b}$ với $\mathbf{A}$ là một ma trận tam giác trên. Nhận thấy rằng phương trình này có thể giải mà không cần tính ma trận nghịch đảo $\mathbf{A}^{-1}$ (quá trình tính ma trận nghịch đảo thường tốn khá nhiều thời gian), thay vào đó, ta có thể giải $x_n$ dựa vào phương trình cuối cùng. Sau khi có $x_n$, ta có thể thay nó vào phương trình gần cuối để suy ra $x_{n-1}$. Tiếp tục quá trình này, ta sẽ có nghiệm cuối cùng $\mathbf{x}$. Quá trình giải từ cuối lên đầu và thay toàn bộ các thành phần đã tìm được vào phương trình hiện tại được gọi là *back substitution*. Nếu ma trận hệ số là một ma trận tam giác dưới, hệ phương trình có thể được giải bằng một quá trình ngược lại – lần lượt tính $x_1$ rồi $x_2, \dots, x_n$, quá trình này được gọi là *forward substitution*.

## 1.6 Định thức {#dinh-thuc}

### 1.6.1 Định nghĩa

Định thức của một ma trận vuông $\mathbf{A}$ được ký hiệu là $\det(\mathbf{A})$ hoặc $\det \mathbf{A}$. Có nhiều cách định nghĩa khác nhau của *định thức* (*determinant*). Chúng ta sẽ sử dụng cách định nghĩa dựa trên quy nạp theo bậc $n$ của ma trận.

Với $n = 1$, $\det(\mathbf{A})$ chính là phần tử duy nhất của ma trận đó.

Với một ma trận vuông bậc $n > 1$:

$$\mathbf{A} = \begin{bmatrix}a_{11} & a_{12} & \dots & a_{1n} \\ a_{21} & a_{22} & \dots & a_{2n} \\ \dots & \dots & \ddots & \dots \\ a_{n1} & a_{n2} & \dots & a_{nn}\end{bmatrix} \Rightarrow \det(\mathbf{A}) = \sum_{j=1}^n (-1)^{i+j}a_{ij}\det(\mathbf{A}_{ij}) \tag{1.11}$$

Trong đó $1 \leq i \leq n$ bất kỳ và $\mathbf{A}_{ij}$ là *phần bù đại số* của $\mathbf{A}$ ứng với phần tử ở hàng $i$, cột $j$. Phần bù đại số này là một *ma trận con* của $\mathbf{A}$ nhận được từ $\mathbf{A}$ bằng cách xóa hàng thứ $i$ và cột thứ $j$ của nó. Đây chính là cách tính định thức dựa trên cách khai triển hàng thứ $i$ của ma trận<a href="#fn-ch01-1" id="fnref-ch01-1"><sup>1</sup></a>.

<p id="fn-ch01-1"><sup>1</sup> Việc ghi nhớ định nghĩa này không thực sự quan trọng bằng việc ta cần nhớ một vài tính chất của nó. <a href="#fnref-ch01-1">↩</a></p>

### 1.6.2 Tính chất

1. *$\det(\mathbf{A}) = \det(\mathbf{A}^T)$: Một ma trận bất kỳ và chuyển vị của nó có định thức như nhau.*

2. *Định thức của một ma trận đường chéo (và vuông) bằng tích các phần tử trên đường chéo chính. Nói cách khác, nếu $\mathbf{A} = \operatorname{diag}(a_1, a_2, \dots, a_n)$, thì $\det(\mathbf{A}) = a_1a_2\dots a_n$.*

3. *Định thức của một ma trận đơn vị bằng 1.*

4. *Định thức của một tích bằng tích các định thức.*

$$\det(\mathbf{AB}) = \det(\mathbf{A})\det(\mathbf{B}) \tag{1.12}$$

với $\mathbf{A}, \mathbf{B}$ là hai ma trận vuông cùng chiều.

5. *Nếu một ma trận có một hàng hoặc một cột là một vector $\mathbf{0}$, thì định thức của nó bằng 0.*

6. *Một ma trận là khả nghịch khi và chỉ khi định thức của nó khác 0.*

7. *Nếu một ma trận khả nghịch, định thức của ma trận nghịch đảo của nó bằng nghịch đảo định thức của nó.*

$$\det(\mathbf{A}^{-1}) = \frac{1}{\det(\mathbf{A})} \text{ do } \det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det(\mathbf{A}\mathbf{A}^{-1}) = \det(\mathbf{I}) = 1. \tag{1.13}$$

## 1.7 Tổ hợp tuyến tính, không gian sinh {#to-hop-tuyen-tinh}

### 1.7.1 Tổ hợp tuyến tính

Cho các vector khác không $\mathbf{a}_1, \dots, \mathbf{a}_n \in \mathbb{R}^m$ và các số thực $x_1, \dots, x_n \in \mathbb{R}$, vector:

$$\mathbf{b} = x_1\mathbf{a}_1 + x_2\mathbf{a}_2 + \dots + x_n\mathbf{a}_n \tag{1.14}$$

được gọi là một *tổ hợp tuyến tính* (*linear combination*) của $\mathbf{a}_1, \dots, \mathbf{a}_n$. Xét ma trận $\mathbf{A} = [\mathbf{a}_1, \mathbf{a}_2, \dots, \mathbf{a}_n] \in \mathbb{R}^{m\times n}$ và $\mathbf{x} = [x_1, x_2, \dots, x_n]^T$, biểu thức (1.14) có thể được viết lại thành $\mathbf{b} = \mathbf{Ax}$. Ta có thể nói rằng $\mathbf{b}$ là một tổ hợp tuyến tính các cột của $\mathbf{A}$.

Tập hợp tất cả các vector có thể biểu diễn được dưới dạng một tổ hợp tuyến tính của các cột của một ma trận được gọi là *không gian sinh* (*span space*, hoặc gọn là *span*) các cột của ma trận đó. Không gian sinh của một hệ các vector thường được ký hiệu là $\operatorname{span}(\mathbf{a}_1, \dots, \mathbf{a}_n)$. Nếu phương trình:

$$\mathbf{0} = x_1\mathbf{a}_1 + x_2\mathbf{a}_2 + \dots + x_n\mathbf{a}_n \tag{1.15}$$

có nghiệm duy nhất $x_1 = x_2 = \dots = x_n = 0$, ta nói rằng hệ $\{\mathbf{a}_1, \mathbf{a}_2, \dots, \mathbf{a}_n\}$ là một hệ *độc lập tuyến tính* (*linear independence*). Ngược lại, Nếu tồn tại $x_i \neq 0$ sao cho phương trình trên thoả mãn, ta nói rằng đó là một hệ *phụ thuộc tuyến tính* (*linear dependence*).

### 1.7.2 Tính chất

1. *Một hệ là phụ thuộc tuyến tính nếu và chỉ nếu tồn tại một vector trong hệ đó là tổ hợp tuyến tính của các vector còn lại.* Thật vậy, giả sử phương trình (1.15) có nghiệm khác không. Giả sử hệ số khác không là $x_i$, ta sẽ có:

$$\mathbf{a}_i = \frac{-x_1}{x_i}\mathbf{a}_1 + \dots + \frac{-x_{i-1}}{x_i}\mathbf{a}_{i-1} + \frac{-x_{i+1}}{x_i}\mathbf{a}_{i+1} + \dots \frac{-x_n}{x_i}\mathbf{a}_n \tag{1.16}$$

tức $\mathbf{a}_i$ là một tổ hợp tuyến tính của các vector còn lại.

2. *Tập con khác rỗng của một hệ độc lập tuyến tính là một hệ độc lập tuyến tính.*

3. *Tập hợp các cột của một ma trận khả nghịch tạo thành một hệ độc lập tuyến tính.*

Giả sử ma trận $\mathbf{A}$ khả nghịch, phương trình $\mathbf{Ax} = \mathbf{0}$ có nghiệm duy nhất $\mathbf{x} = \mathbf{A}^{-1}\mathbf{0} = \mathbf{0}$. Vì vậy, các cột của $\mathbf{A}$ tạo thành một hệ độc lập tuyến tính.

4. *Nếu $\mathbf{A}$ là một ma trận cao (tall matrix), tức số hàng lớn hơn số cột, $m > n$, thì tồn tại vector $\mathbf{b}$ sao cho $\mathbf{Ax} = \mathbf{b}$ vô nghiệm.*

Việc này có thể dễ hình dung trong không gian ba chiều. Không gian sinh của một vector là một đường thẳng, không gian sinh của hai vector độc lập tuyến tính là một mặt phẳng, tức chỉ biểu diễn được các vector nằm trong mặt phẳng đó.

Ta cũng có thể chứng minh tính chất này bằng phản chứng. Giả sử mọi vector trong không gian $m$ chiều đều nằm trong không gian sinh của một hệ $n < m$ vector là các cột của một ma trận $\mathbf{A}$. Xét các cột của ma trận đơn vị bậc $m$. Vì mọi cột của ma trận này đều có thể biểu diễn dưới dạng một tổ hợp tuyến tính của $n$ vector đã cho nên phương trình $\mathbf{AX} = \mathbf{I}$ có nghiệm. Nếu ta thêm các cột bằng 0 và các hàng bằng 0 vào $\mathbf{A}$ và $\mathbf{X}$ để được các ma trận vuông, ta sẽ có $\begin{bmatrix}\mathbf{A} & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{X} \\ \mathbf{0}\end{bmatrix} = \mathbf{I}$. Việc này chỉ ra rằng $\begin{bmatrix}\mathbf{A} & \mathbf{0}\end{bmatrix}$ là một ma trận khả nghịch trong khi nó có các cột bằng 0. Đây là một điều vô lý vì theo tính chất của định thức, định thức của $\begin{bmatrix}\mathbf{A} & \mathbf{0}\end{bmatrix}$ bằng 0.

5. *Nếu $n > m$, thì $n$ vector bất kỳ trong không gian $m$ chiều tạo thành một hệ phụ thuộc tuyến tính. Xin được bỏ qua phần chứng minh.*

### 1.7.3 Cơ sở của một không gian

Một hệ các vector $\{\mathbf{a}_1, \dots, \mathbf{a}_n\}$ trong không gian vector $m$ chiều $V = \mathbb{R}^m$ được gọi là một *cơ sở* (*basis*) nếu hai điều kiện sau được thoả mãn:

1. $V \equiv \operatorname{span}(\mathbf{a}_1, \dots, \mathbf{a}_n)$

2. $\{\mathbf{a}_1, \dots, \mathbf{a}_n\}$ là một hệ độc lập tuyến tính.

Khi đó mọi vector $\mathbf{b} \in V$ đều có thể biểu diễn *duy nhất* dưới dạng một tổ hợp tuyến tính của các $\mathbf{a}_i$.

Từ hai tính chất cuối ở mục trước, ta có thể suy ra rằng $m = n$.

### 1.7.4 Range và Null space

Với mỗi ma trận $\mathbf{A} \in \mathbb{R}^{m\times n}$, có hai không gian con quan trọng ứng với ma trận này.

1. Range của $\mathbf{A}$. Range của $\mathbf{A}$, được định nghĩa là:

$$\mathcal{R}(\mathbf{A}) = \{\mathbf{y} \in \mathbb{R}^m : \exists\mathbf{x} \in \mathbb{R}^n, \mathbf{Ax} = \mathbf{y}\} \tag{1.17}$$

Nói cách khác, $\mathcal{R}(\mathbf{A})$ là tập hợp các điểm là tổ hợp tuyến tính của các cột của $\mathbf{A}$, hay chính là không gian sinh (span) của các cột của $\mathbf{A}$. $\mathcal{R}(\mathbf{A})$ là một không gian con của $\mathbb{R}^m$ với số chiều chính bằng số lượng lớn nhất các cột của $\mathbf{A}$ độc lập tuyến tính.

2. Null của $\mathbf{A}$, ký hiệu là $\mathcal{N}(\mathbf{A})$, được định nghĩa là:

$$\mathcal{N}(\mathbf{A}) = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{Ax} = \mathbf{0}\} \tag{1.18}$$

Mỗi vector trong $\mathcal{N}(\mathbf{A})$ chính là một bộ các hệ số làm cho tổ hợp tuyến tính các cột của $\mathbf{A}$ tạo thành một vector 0. $\mathcal{N}(\mathbf{A})$ có thể được chứng minh là một không gian con trong $\mathbb{R}^n$. Khi các cột của $\mathbf{A}$ là độc lập tuyến tính, theo định nghĩa, $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$ (chỉ gồm vector $\mathbf{0}$).

$\mathcal{R}(\mathbf{A})$ và $\mathcal{N}(\mathbf{A})$ là các không gian con vector với số chiều lần lượt là $\dim(\mathcal{R}(\mathbf{A}))$ và $\dim(\mathcal{N}(\mathbf{A}))$, ta có tính chất quan trọng sau đây:

$$\dim(\mathcal{R}(\mathbf{A})) + \dim(\mathcal{N}(\mathbf{A})) = n \tag{1.19}$$

## 1.8 Hạng của ma trận {#hang-ma-tran}

Xét một ma trận $\mathbf{A} \in \mathbb{R}^{m\times n}$. *Hạng* (*rank*) của ma trận này, ký hiệu là $\text{rank}(\mathbf{A})$, được định nghĩa là số lượng lớn nhất các cột của nó tạo thành một hệ độc lập tuyến tính.

Một vài tính chất của hạng ma trận:

1. $\text{rank}(\mathbf{A}) = \text{rank}(\mathbf{A}^T)$.
2. $\text{rank}(\mathbf{AB}) \leq \min(\text{rank}(\mathbf{A}), \text{rank}(\mathbf{B}))$.
3. Với hai ma trận cùng kích thước, $\text{rank}(\mathbf{A} + \mathbf{B}) \leq \text{rank}(\mathbf{A}) + \text{rank}(\mathbf{B})$.
4. $\text{rank}(\mathbf{A}) + \text{rank}(\mathbf{B}) - n \leq \text{rank}(\mathbf{AB})$ nếu $\mathbf{A}$ là ma trận có số cột là $n$, $\mathbf{B}$ là ma trận có số hàng là $n$. Đây chính là bất đẳng thức Sylvester về hạng của ma trận.

$$\text{rank}(\mathbf{A}) + \text{rank}(\mathbf{B}) - n \leq \text{rank}(\mathbf{AB})$$

Xét một ma trận vuông $\mathbf{A} \in \mathbb{R}^{n\times n}$, hai điều kiện bất kỳ dưới đây là tương đương:

1. $\mathbf{A}$ khả nghịch.
2. Các cột của $\mathbf{A}$ tạo thành một hệ độc lập tuyến tính.
3. $\det(\mathbf{A}) \neq 0$.
4. $\text{rank}(\mathbf{A}) = n$.

## 1.9 Hệ trực chuẩn, ma trận trực giao {#truc-chuan-truc-giao}

### 1.9.1 Vector trực giao và trực chuẩn

Xét các vector $\mathbf{u}_1, \dots, \mathbf{u}_m \in \mathbb{R}^n$, chúng được gọi là *trực giao* (*orthogonal*) với nhau nếu tích vô hướng của hai vector bất kỳ trong chúng bằng 0:

$$\mathbf{u}_i \neq \mathbf{0}; ~ \mathbf{u}_i^T\mathbf{u}_j = 0 ~ \forall 1 \leq i \neq j \leq m \tag{1.20}$$

Nếu các vector này còn đều có độ dài Euclidean (xem thêm phần $\ell_2$ norm) bằng 1 thì chúng được gọi là *trực chuẩn* (*orthonormal*):

$$\mathbf{u}_i^T\mathbf{u}_j = \begin{cases}1 & \text{khi } i = j \\ 0 & \text{o.w.}\end{cases} \tag{1.21}$$

(o.w. là cách viết ngắn gọn của *trong các trường hợp còn lại* (viết tắt của *otherwise*).)

### 1.9.2 Ma trận trực giao và unitary

Một ma trận vuông $\mathbf{U}$ có các cột tạo thành một hệ trực chuẩn được gọi là một *ma trận trực giao* (*orthogonal matrix*). Nếu các phần tử của ma trận là số phức, ma trận có các cột tạo thành một hệ trực chuẩn được gọi là một *ma trận unitary* (*unitary matrix*).

Nếu $\mathbf{U}$ là ma trận trực giao (hoặc unitary) thì $\mathbf{U}^T\mathbf{U} = \mathbf{U}\mathbf{U}^T = \mathbf{I}$ (hoặc $\mathbf{U}^H\mathbf{U} = \mathbf{U}\mathbf{U}^H = \mathbf{I}$). Ma trận loại này không được gọi là ma trận trực chuẩn.

Nếu $\mathbf{U}$ là ma trận trực giao thì:

$$\mathbf{U}^{-1} = \mathbf{U}^T \tag{1.22}$$

nghịch đảo của nó chính là chuyển vị của nó. Điều này suy ra một tính chất quan trọng: $\det(\mathbf{U}) = \pm 1$. Thật vậy, vì $\mathbf{U}^T\mathbf{U} = \mathbf{I}$, lấy định thức hai vế ta có $\det(\mathbf{U}^T)\det(\mathbf{U}) = \det(\mathbf{U})^2 = 1$, vậy $\det(\mathbf{U}) = 1$ hoặc $\det(\mathbf{U}) = -1$.

$$\det(\mathbf{U}) = \pm 1 \tag{1.23}$$

Giả sử $\hat{\mathbf{U}} \in \mathbb{R}^{m\times r}, r < m$ là một ma trận con của ma trận trực giao $\mathbf{U}$ được tạo bởi $r$ cột của $\mathbf{U}$, ta sẽ có $\hat{\mathbf{U}}^T\hat{\mathbf{U}} = \mathbf{I}_r$.

## 1.10 Biểu diễn vector trong các hệ cơ sở khác nhau {#bieu-dien-he-co-so}

Xét một hệ cơ sở đặc biệt trong $\mathbb{R}^m$ bao gồm các vector mà tất cả các phần tử đều bằng 0 trừ một phần tử bằng 1 ở các vị trí khác nhau. Hệ này được gọi là *hệ cơ sở đơn vị* (hoặc *hệ đơn vị*, hoặc *hệ chính tắc*). Mỗi vector $\mathbf{x} \in \mathbb{R}^m$ có thể được biểu diễn duy nhất dưới dạng:

$$\mathbf{x} = x_1\mathbf{e}_1 + x_2\mathbf{e}_2 + \dots + x_m\mathbf{e}_m \tag{1.24}$$

trong đó các $\mathbf{e}_i$ là các vector đơn vị, còn các $x_i$ chính là các phần tử của $\mathbf{x}$.

<figure id="fig-1-1">
  <img src="/figures/ch01/fig-1-1.jpg" alt="Hình 1.1 Chuyển đổi tọa độ trong các hệ cơ sở khác nhau">
  <figcaption><strong>Hình 1.1</strong> Chuyển đổi tọa độ trong các hệ cơ sở khác nhau. Trong hệ toạ độ Oe₁e₂, x có toạ độ là (x₁, x₂). Trong hệ toạ độ Ou₁u₂, x có toạ độ là (y₁, y₂).</figcaption>
</figure>

Giả sử có một hệ cơ sở khác $\mathbf{u}_1, \mathbf{u}_2, \dots, \mathbf{u}_m$ (các vector này độc lập tuyến tính), biểu diễn của vector $\mathbf{x}$ trong hệ cơ sở mới này có dạng:

$$\mathbf{x} = y_1\mathbf{u}_1 + y_2\mathbf{u}_2 + \dots + y_m\mathbf{u}_m = \mathbf{Uy} \tag{1.25}$$

với $\mathbf{U} = [\mathbf{u}_1 \dots \mathbf{u}_m]$. Lúc này, vector $\mathbf{y} = [y_1, y_2, \dots, y_m]^T$ chính là biểu diễn của $\mathbf{x}$ trong hệ cơ sở mới. Biểu diễn này là duy nhất vì $\mathbf{y} = \mathbf{U}^{-1}\mathbf{x}$.

Trong các ma trận đóng vai trò như hệ cơ sở, các ma trận trực giao, tức $\mathbf{U}^T\mathbf{U} = \mathbf{I}$, được quan tâm nhiều hơn vì nghịch đảo của chúng chính là chuyển vị của chúng: $\mathbf{U}^{-1} = \mathbf{U}^T$. Khi đó, $\mathbf{y}$ có thể được tính một cách nhanh chóng $\mathbf{y} = \mathbf{U}^T\mathbf{x}$. Từ đó suy ra: $y_i = \mathbf{x}^T\mathbf{u}_i = \mathbf{u}_i^T\mathbf{x}, i = 1, \dots, m$. Dưới góc nhìn hình học, hệ trực giao tạo thành một hệ trục toạ độ Descartes vuông góc mà chúng ta đã quen thuộc trong không gian hai chiều hoặc ba chiều.

Có thể nhận thấy rằng vector $\mathbf{0}$ được biểu diễn như nhau trong mọi hệ cơ sở. <FigRef figs="1.1">Hình 1.1</FigRef> là một ví dụ về việc chuyển hệ cơ sở trong không gian hai chiều.

Việc chuyển đổi hệ cơ sở sử dụng ma trận trực giao có thể được coi như một phép xoay trục toạ độ. Nhìn theo một cách khác, đây cũng chính là một phép xoay vector dữ liệu theo chiều ngược lại nếu ta coi các trục toạ độ là cố định. Trong chương Principal Component Analysis, chúng ta sẽ thấy được một ứng dụng quan trọng của việc đổi hệ cơ sở.

## 1.11 Trị riêng và vector riêng {#tri-rieng-vector-rieng}

### 1.11.1 Định nghĩa

Cho một ma trận vuông $\mathbf{A} \in \mathbb{R}^{n\times n}$, một vector $\mathbf{x} \in \mathbb{R}^n (\mathbf{x} \neq \mathbf{0})$ và một số vô hướng (có thể thực hoặc phức) $\lambda$. Nếu $\mathbf{Ax} = \lambda\mathbf{x}$, thì ta nói $\lambda$ và $\mathbf{x}$ là một cặp *trị riêng, vector riêng* (*eigenvalue, eigenvector*) của ma trận $\mathbf{A}$.

Từ định nghĩa ta cũng có $(\mathbf{A} - \lambda\mathbf{I})\mathbf{x} = 0$, tức $\mathbf{x}$ nằm trong null space của $\mathbf{A} - \lambda\mathbf{I}$. Vì $\mathbf{x} \neq 0$, $\mathbf{A} - \lambda\mathbf{I}$ là một ma trận không khả nghịch. Nói cách khác $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$, tức $\lambda$ là nghiệm của phương trình $\det(\mathbf{A} - t\mathbf{I}) = 0$. Định thức này là một đa thức bậc $n$ của $t$, được gọi là *đa thức đặc trưng* (*characteristic polynomial*) của $\mathbf{A}$, được ký hiệu là $p_{\mathbf{A}}(t)$. Tập hợp tất cả các trị riêng của một ma trận vuông còn được gọi là *phổ* (*spectrum*) của ma trận đó.

### 1.11.2 Tính chất

1. Nếu $\mathbf{x}$ là một vector riêng của $\mathbf{A}$ ứng với $\lambda$ thì $k\mathbf{x}, \forall k \neq 0$ cũng là vector riêng ứng với trị riêng đó. Nếu $\mathbf{x}_1, \mathbf{x}_2$ là hai vector riêng ứng với cùng trị riêng $\lambda$, thì tổng của chúng cũng là một vector ứng với trị riêng đó. Từ đó suy ra tập hợp các vector riêng ứng với một trị riêng của một ma trận vuông tạo thành một không gian vector con, thường được gọi là *không gian riêng* (*eigenspace*) ứng với trị riêng đó.

2. Mọi ma trận vuông bậc $n$ đều có $n$ trị riêng (kể cả lặp) và có thể là các số phức.

3. Tích của tất cả các trị riêng của một ma trận bằng định thức của ma trận đó. Tổng tất cả các trị riêng của một ma trận bằng tổng các phần tử trên đường chéo của ma trận đó.

4. Phổ của một ma trận bằng phổ của ma trận chuyển vị của nó.

5. Nếu $\mathbf{A}, \mathbf{B}$ là các ma trận vuông cùng bậc thì $p_{\mathbf{AB}}(t) = p_{\mathbf{BA}}(t)$. Điều này nghĩa là, mặc dù tích của hai ma trận không có tính chất giao hoán, đa thức đặc trưng của $\mathbf{AB}$ và $\mathbf{BA}$ là như nhau. Tức phổ của hai tích này là trùng nhau.

6. Với ma trận đối xứng (hoặc tổng quát, Hermitian), tất cả các trị riêng của nó đều là các số thực. Thật vậy, giả sử $\lambda$ là một trị riêng của một ma trận Hermitian $\mathbf{A}$ và $\mathbf{x}$ là một vector riêng ứng với trị riêng đó. Từ định nghĩa ta suy ra:

$$\mathbf{Ax} = \lambda\mathbf{x} \Rightarrow (\mathbf{Ax})^H = \bar{\lambda}\mathbf{x}^H \Rightarrow \bar{\lambda}\mathbf{x}^H = \mathbf{x}^H\mathbf{A} \tag{1.26}$$

với $\bar{\lambda}$ là liên hiệp phức của số vô hướng $\lambda$. Nhân cả hai vế vào bên phải với $\mathbf{x}$ ta có:

$$\bar{\lambda}\mathbf{x}^H\mathbf{x} = \mathbf{x}^H\mathbf{Ax} = \lambda\mathbf{x}^H\mathbf{x} \Rightarrow (\lambda - \bar{\lambda})\mathbf{x}^H\mathbf{x} = 0 \tag{1.27}$$

vì $\mathbf{x} \neq 0$ nên $\mathbf{x}^H\mathbf{x} \neq 0$. Từ đó suy ra $\bar{\lambda} = \lambda$, tức $\lambda$ phải là một số thực.

7. Nếu $(\lambda, \mathbf{x})$ là một cặp trị riêng, vector riêng của một ma trận khả nghịch $\mathbf{A}$, thì $(\frac{1}{\lambda}, \mathbf{x})$ là một cặp trị riêng, vector riêng của $\mathbf{A}^{-1}$, vì $\mathbf{Ax} = \lambda\mathbf{x} \Rightarrow \frac{1}{\lambda}\mathbf{x} = \mathbf{A}^{-1}\mathbf{x}$.

## 1.12 Chéo hoá ma trận {#cheo-hoa-ma-tran}

Việc phân tích một đại lượng toán học ra thành các đại lượng nhỏ hơn mang lại nhiều hiệu quả. Phân tích một số thành tích các thừa số nguyên tố giúp kiểm tra một số có bao nhiêu ước số. Phân tích đa thức thành nhân tử giúp tìm nghiệm của đa thức. Việc phân tích một ma trận thành tích của các ma trận có dạng đặc biệt khác (quá trình này được gọi là *matrix decomposition*) cũng mang lại nhiều lợi ích trong việc giải hệ phương trình một cách hiệu quả, tính lũy thừa của ma trận, xấp xỉ ma trận, nén dữ liệu, phân cụm dữ liệu, v.v. Trong mục này, chúng ta sẽ ôn lại một phương pháp matrix decomposition quen thuộc–phương pháp chéo hoá ma trận (*diagonalization* hoặc *eigendecomposition*).

Giả sử $\mathbf{x}_1, \dots, \mathbf{x}_n \neq \mathbf{0}$ là các vector riêng của một ma trận vuông $\mathbf{A}$ ứng với các trị riêng $\lambda_1, \dots, \lambda_n$ (có thể lặp hoặc là các số phức) của nó. Tức là $\mathbf{Ax}_i = \lambda_i\mathbf{x}_i, \forall i = 1, \dots, n$.

Đặt $\mathbf{\Lambda} = \operatorname{diag}(\lambda_1, \lambda_2, \dots, \lambda_n)$, và $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_n]$, ta sẽ có $\mathbf{AX} = \mathbf{X\Lambda}$. Hơn nữa, nếu các vector riêng $\mathbf{x}_1, \dots, \mathbf{x}_n$ là độc lập tuyến tính, ma trận $\mathbf{X}$ là một ma trận khả nghịch. Khi đó ta có thể viết $\mathbf{A}$ dưới dạng tích của ba ma trận:

$$\mathbf{A} = \mathbf{X\Lambda X}^{-1} \tag{1.28}$$

Các vector riêng $\mathbf{x}_i$ thường được chọn sao cho $\mathbf{x}_i^T\mathbf{x}_i = 1$. Cách biểu diễn một ma trận như (1.28) được gọi là *eigendecomposition* vì nó tách ra thành tích của các ma trận đặc biệt dựa trên vector riêng (*eigenvectors*) và trị riêng (*eigenvalues*). Ma trận các trị riêng $\mathbf{\Lambda}$ là một ma trận đường chéo. Vì vậy, cách khai triển này cũng có tên gọi là chéo hoá ma trận.

Tính chất:

1. Khái niệm chéo hoá ma trận chỉ áp dụng với ma trận vuông. Vì không có định nghĩa vector riêng hay trị riêng cho ma trận không vuông.

2. Không phải ma trận vuông nào cũng có thể *chéo hoá được* (*diagonalizable*). Một ma trận vuông bậc $n$ là chéo hoá được nếu và chỉ nếu nó có đủ $n$ trị riêng độc lập tuyến tính.

3. Nếu một ma trận là chéo hoá được, có nhiều hơn một cách chéo hoá ma trận đó. Chỉ cần đổi vị trí của các $\lambda_i$ và vị trí tương ứng các cột của $\mathbf{X}$, ta sẽ có một cách chéo hoá mới.

4. Nếu $\mathbf{A}$ có thể viết được dưới dạng (1.28), khi đó các lũy thừa của nó cũng chéo hoá được. Cụ thể:

$$\mathbf{A}^2 = (\mathbf{X\Lambda X}^{-1})(\mathbf{X\Lambda X}^{-1}) = \mathbf{X\Lambda}^2\mathbf{X}^{-1}; \quad \mathbf{A}^k = \mathbf{X\Lambda}^k\mathbf{X}^{-1}, \forall k \in \mathbb{N} \tag{1.29}$$

Xin chú ý rằng nếu $\lambda$ và $\mathbf{x}$ là một cặp (trị riêng, vector riêng) của $\mathbf{A}$, thì $\lambda^k$ và $\mathbf{x}$ là một cặp (trị riêng, vector riêng) của $\mathbf{A}^k$. Thật vậy, $\mathbf{A}^k\mathbf{x} = \mathbf{A}^{k-1}(\mathbf{Ax}) = \lambda\mathbf{A}^{k-1}\mathbf{x} = \dots = \lambda^k\mathbf{x}$.

5. Nếu $\mathbf{A}$ khả nghịch, thì $\mathbf{A}^{-1} = (\mathbf{X\Lambda X}^{-1})^{-1} = \mathbf{X\Lambda}^{-1}\mathbf{X}^{-1}$. Vậy chéo hoá ma trận cũng có ích trong việc tính ma trận nghịch đảo.

## 1.13 Ma trận xác định dương {#ma-tran-xac-dinh-duong}

### 1.13.1 Định nghĩa

Một ma trận đối xứng<a href="#fn-ch01-2" id="fnref-ch01-2"><sup>2</sup></a> $\mathbf{A} \in \mathbb{R}^{n\times n}$ được gọi là *xác định dương* (*positive definite*) nếu:

$$\mathbf{x}^T\mathbf{Ax} > 0, \forall\mathbf{x} \in \mathbb{R}^n, \mathbf{x} \neq \mathbf{0}. \tag{1.30}$$

Một ma trận đối xứng $\mathbf{A} \in \mathbb{R}^{n\times n}$ được gọi là *nửa xác định dương* (*positive semidefinite*) nếu:

$$\mathbf{x}^T\mathbf{Ax} \geq 0, \forall\mathbf{x} \in \mathbb{R}^n, \mathbf{x} \neq \mathbf{0}. \tag{1.31}$$

Trên thực tế, ma trận nửa xác định dương, được viết tắt là *PSD*, được sử dụng nhiều hơn.

<p id="fn-ch01-2"><sup>2</sup> Chú ý, tồn tại những ma trận không đối xứng thoả mãn điều kiện (1.30). Ta sẽ không xét những ma trận này. <a href="#fnref-ch01-2">↩</a></p>

Ma trận *xác định âm* (*negative definite*) và *nửa xác định âm* (*negative semi-definite*) cũng được định nghĩa tương tự.

Ký hiệu $\mathbf{A} \succ 0, \succeq 0, \prec 0, \preceq 0$ được dùng để chỉ một ma trận là xác định dương, nửa xác định dương, xác định âm, nửa xác định âm, theo thứ tự đó. Ký hiệu $\mathbf{A} \succ \mathbf{B}$ cũng được dùng để chỉ ra rằng $\mathbf{A} - \mathbf{B} \succ 0$.

Mở rộng, một ma trận phức, Hermitian $\mathbf{A} \in \mathbb{C}^{n\times n}$ được gọi là xác định dương nếu:

$$\mathbf{x}^H\mathbf{Ax} > 0, \forall\mathbf{x} \in \mathbb{C}^n, \mathbf{x} \neq \mathbf{0}. \tag{1.32}$$

Ví dụ, $\mathbf{A} = \begin{bmatrix}1 & -1 \\ -1 & 1\end{bmatrix}$ là nửa xác định dương vì với mọi vector $\mathbf{x} = \begin{bmatrix}u \\ v\end{bmatrix}$, ta có:

$$\mathbf{x}^T\mathbf{Ax} = [u ~ v]\begin{bmatrix}1 & -1 \\ -1 & 1\end{bmatrix}\begin{bmatrix}u \\ v\end{bmatrix} = u^2 + v^2 - 2uv = (u-v)^2 \geq 0, \forall u, v \in \mathbb{R} \tag{1.33}$$

### 1.13.2 Tính chất

1. *Mọi trị riêng của một ma trận xác định dương đều là một số thực dương.*

Trước hết, các trị riêng của các ma trận dạng này là số thực vì các ma trận đều là đối xứng. Để chứng minh chúng là các số thực dương, ta giả sử $\lambda$ là một trị riêng của một ma trận xác định dương $\mathbf{A}$ và $\mathbf{x} \neq \mathbf{0}$ là một vector riêng ứng với trị riêng đó. Nhân vào bên trái cả hai vế của $\mathbf{Ax} = \lambda\mathbf{x}$ với $\mathbf{x}^H$ ta có:

$$\lambda\mathbf{x}^H\mathbf{x} = \mathbf{x}^H\mathbf{Ax} > 0 \tag{1.34}$$

(ở đây Hermitian được dùng để xét tổng quát cho cả trường hợp ma trận phức). Vì $\mathbf{x}^H\mathbf{x}$ luôn dương với mọi $\mathbf{x}$ nên ta phải có $\lambda > 0$. Tương tự, ta có thể chứng minh được rằng mọi trị riêng của một ma trận nửa xác định dương là không âm.

2. *Mọi ma trận xác định dương là khả nghịch. Hơn nữa, định thức của nó là một số dương.*

Điều này được trực tiếp suy ra từ tính chất 1. Nhắc lại rằng định thức của một ma trận bằng tích tất cả các trị riêng của nó.

3. *Tiêu chuẩn Sylvester: Một ma trận Hermitian là xác định dương nếu và chỉ nếu mọi leading principal minors của nó là dương. Một ma trận Hermitian là nửa xác định dương nếu mọi principal minors của nó là không âm. Đây là một tiêu chuẩn để kiểm tra một ma trận Hermitian $\mathbf{A} \in \mathbb{R}^{n\times n}$ có là (nửa) xác định dương hay không. Ở đây, leading principal minors và principal minors được định nghĩa như sau:*

Gọi $I$ là một tập con bất kỳ của $\{1, 2, \dots, n\}$, $\mathbf{A}_I$ là ma trận con của $\mathbf{A}$ nhận được bằng cách trích ra các hàng và cột có chỉ số nằm trong $I$ của $\mathbf{A}$. Khi đó, $\mathbf{A}_I$ và $\det(\mathbf{A}_I)$ lần lượt được gọi là một *ma trận con chính* (*principal submatrix*) và *principal minor* của $\mathbf{A}$. Nếu $I$ chỉ bao gồm các số tự nhiên liên tiếp từ 1 đến $k \leq n$, ta nói $\mathbf{A}_I$ và $\det(\mathbf{A}_I)$ lần lượt là một *leading principal submatrix* và *leading principal minor* bậc $k$ của $\mathbf{A}$.

4. *$\mathbf{A} = \mathbf{B}^H\mathbf{B}$ là nửa xác định dương với mọi ma trận $\mathbf{B}$ ($\mathbf{B}$ không nhất thiết vuông).*

Thật vậy, với mọi vector $\mathbf{x} \neq 0$ với chiều phù hợp, $\mathbf{x}^H\mathbf{Ax} = \mathbf{x}^H\mathbf{B}^H\mathbf{Bx} = (\mathbf{Bx})^H(\mathbf{Bx}) \geq 0$.

5. *Khai triển Cholesky (Cholesky decomposition): Mọi ma trận Hermitian, nửa xác định dương $\mathbf{A}$ đều biểu diễn được duy nhất dưới dạng $\mathbf{A} = \mathbf{LL}^H$, trong đó $\mathbf{L}$ là một ma trận tam giác dưới với các thành phần trên đường chéo là thực dương.*

6. *Nếu $\mathbf{A}$ là một ma trận nửa xác định dương, thì $\mathbf{x}^T\mathbf{Ax} = 0 \Leftrightarrow \mathbf{Ax} = 0$.*

Nếu $\mathbf{Ax} = 0 \Rightarrow \mathbf{x}^T\mathbf{Ax} = 0$ một cách hiển nhiên.

Nếu $\mathbf{x}^T\mathbf{Ax} = 0$. Với vector $\mathbf{y} \neq \mathbf{0}$ bất kỳ có cùng kích thước với $\mathbf{x}$, xét hàm số sau đây:

$$f(\lambda) = (\mathbf{x} + \lambda\mathbf{y})^T\mathbf{A}(\mathbf{x} + \lambda\mathbf{y}) \tag{1.35}$$

Hàm số này không âm với mọi $\lambda$ vì $\mathbf{A}$ là một ma trận nửa xác định dương. Đây là một tam thức bậc hai của $\lambda$:

$$f(\lambda) = \mathbf{y}^T\mathbf{Ay}\lambda^2 + 2\mathbf{y}^T\mathbf{Ax}\lambda + \mathbf{x}^T\mathbf{Ax} = \mathbf{y}^T\mathbf{Ay}\lambda^2 + 2\mathbf{y}^T\mathbf{Ax}\lambda \tag{1.36}$$

Xét hai trường hợp:

- $\mathbf{y}^T\mathbf{Ay} = 0$. Khi đó, $f(\lambda) = 2\mathbf{y}^T\mathbf{Ax}\lambda \geq 0, \forall\lambda$ nếu và chỉ nếu $\mathbf{y}^T\mathbf{Ax} = 0$.
- $\mathbf{y}^T\mathbf{Ay} > 0$. Khi đó tam thức bậc hai $f(\lambda) \geq 0, \forall\lambda$ nếu và chỉ nếu $\Delta' = (\mathbf{y}^T\mathbf{Ax})^2 \leq 0$ vì hệ số ứng với thành phần bậc hai bằng $\mathbf{y}^T\mathbf{Ay} > 0$. Điều này cũng đồng nghĩa với việc $\mathbf{y}^T\mathbf{Ax} = 0$

Tóm lại, $\mathbf{y}^T\mathbf{Ax} = 0, \forall\mathbf{y} \neq \mathbf{0}$. Điều này chỉ xảy ra nếu $\mathbf{Ax} = 0$. <span class="qed">$\square$</span>

## 1.14 Chuẩn của vector và ma trận {#chuan-vector-ma-tran}

Trong không gian một chiều, khoảng cách giữa hai điểm là trị tuyệt đối của hiệu giữa hai giá trị đó. Trong không gian hai chiều, tức mặt phẳng, chúng ta thường dùng khoảng cách Euclid để đo khoảng cách giữa hai điểm. Khoảng cách này chính là đại lượng chúng ta thường nói bằng ngôn ngữ thông thường là *đường chim bay*. Đôi khi, để đi từ một điểm này tới một điểm kia, con người chúng ta không thể đi bằng đường chim bay được mà còn phụ thuộc vào việc đường đi nối giữa hai điểm có dạng như thế nào.

Việc đo khoảng cách giữa hai điểm dữ liệu nhiều chiều, tức hai vector, là rất cần thiết trong Machine Learning. Và đó chính là lý do mà khái niệm *chuẩn* (*norm*) ra đời. Để xác định khoảng cách giữa hai vector $\mathbf{y}$ và $\mathbf{z}$, người ta thường áp dụng một hàm số lên vector hiệu $\mathbf{x} = \mathbf{y} - \mathbf{z}$. Hàm số này cần có một vài tính chất đặc biệt.

<figure id="fig-1-2">
  <img src="/figures/ch01/fig-1-2.jpg" alt="Hình 1.2 Minh họa l1 norm và l2 norm trong không gian hai chiều">
  <figcaption><strong>Hình 1.2</strong> Minh họa ℓ₁ norm và ℓ₂ norm trong không gian hai chiều. ℓ₂ norm chính là khoảng cách giữa hai điểm trong mặt phẳng. Trong khi đó ℓ₁ norm là quãng đường ngắn nhất giữa hai điểm nếu chỉ được đi theo các đường song song với các trục tọa độ.</figcaption>
</figure>

<CalloutBox type="definition" title="Định nghĩa 1.1: Norm">

Một hàm số $f: \mathbb{R}^n \to \mathbb{R}$ được gọi là một norm nếu nó thỏa mãn ba điều kiện sau đây:

1. $f(\mathbf{x}) \geq 0$. Dấu bằng xảy ra $\Leftrightarrow \mathbf{x} = \mathbf{0}$.
2. $f(\alpha\mathbf{x}) = |\alpha|f(\mathbf{x}), \quad \forall\alpha \in \mathbb{R}$
3. $f(\mathbf{x}_1) + f(\mathbf{x}_2) \geq f(\mathbf{x}_1 + \mathbf{x}_2), \quad \forall\mathbf{x}_1, \mathbf{x}_2 \in \mathbb{R}^n$

</CalloutBox>

**Điều kiện thứ nhất** là dễ hiểu vì khoảng cách không thể là một số âm. Hơn nữa, khoảng cách giữa hai điểm $\mathbf{y}$ và $\mathbf{z}$ bằng 0 nếu và chỉ nếu hai điểm nó trùng nhau, tức $\mathbf{x} = \mathbf{y} - \mathbf{z} = \mathbf{0}$.

**Điều kiện thứ hai** cũng có thể được lý giải như sau. Nếu ba điểm $\mathbf{y}, \mathbf{v}$ và $\mathbf{z}$ thẳng hàng, hơn nữa $\mathbf{v} - \mathbf{y} = \alpha(\mathbf{v} - \mathbf{z})$ thì khoảng cách giữa $\mathbf{v}$ và $\mathbf{y}$ gấp $|\alpha|$ lần khoảng cách giữa $\mathbf{v}$ và $\mathbf{z}$.

**Điều kiện thứ ba** chính là bất đẳng thức tam giác nếu ta coi $\mathbf{x}_1 = \mathbf{y} - \mathbf{w}, \mathbf{x}_2 = \mathbf{w} - \mathbf{z}$ với $\mathbf{w}$ là một điểm bất kỳ trong cùng không gian.

### 1.14.1 Một số chuẩn vector thường dùng

Độ dài Euclid của một vector $\mathbf{x} \in \mathbb{R}^n$ chính là một norm, norm này được gọi là $\ell_2$ norm hoặc Euclidean norm:

$$\lVert\mathbf{x}\rVert_2 = \sqrt{x_1^2 + x_2^2 + \dots + x_n^2} \tag{1.37}$$

Bình phương của $\ell_2$ norm chính là tích vô hướng của một vector với chính nó, $\lVert\mathbf{x}\rVert_2^2 = \mathbf{x}^T\mathbf{x}$. Với $p$ **là một số không nhỏ hơn 1** bất kỳ, hàm số:

$$\lVert\mathbf{x}\rVert_p = (|x_1|^p + |x_2|^p + \dots + |x_n|^p)^{\frac{1}{p}} \tag{1.38}$$

được chứng minh thỏa mãn ba điều kiện của norm, và được gọi là $\ell_p$ norm.

Có một vài giá trị của $p$ thường được dùng:

1. Khi $p = 2$ chúng ta có $\ell_2$ norm như ở trên.

2. Khi $p = 1$ chúng ta có $\ell_1$ norm: $\lVert\mathbf{x}\rVert_1 = |x_1| + |x_2| + \dots + |x_n|$ là tổng các trị tuyệt đối của từng phần tử của $\mathbf{x}$. <FigRef figs="1.2">Hình 1.2</FigRef> là một ví dụ sánh $\ell_1$ norm và $\ell_2$ norm trong không gian hai chiều. $\ell_2$ norm (màu xanh) chính là đường thẳng *chim bay* nối giữa hai vector $\mathbf{x}$ và $\mathbf{y}$. Khoảng cách $\ell_1$ norm giữa hai điểm này (màu đỏ) có thể diễn giải như là đường đi từ $\mathbf{x}$ tới $\mathbf{y}$ trong một thành phố mà đường phố tạo thành hình bàn cờ. Chúng ta chỉ có cách đi dọc theo cạnh của bàn cờ mà không được đi thẳng như đường chim bay.

3. Khi $p \to \infty$, giả sử $i = \arg\max_{j=1,2,\dots,n} |x_j|$. Khi đó:

$$\lVert\mathbf{x}\rVert_p = |x_i|\left(1 + \left|\frac{x_1}{x_i}\right|^p + \dots + \left|\frac{x_{i-1}}{x_i}\right|^p + \left|\frac{x_{i+1}}{x_i}\right|^p + \dots + \left|\frac{x_n}{x_i}\right|^p\right)^{\frac{1}{p}} \tag{1.39}$$

Ta thấy rằng:

$$\lim_{p\to\infty}\left(1 + \left|\frac{x_1}{x_i}\right|^p + \dots + \left|\frac{x_{i-1}}{x_i}\right|^p + \left|\frac{x_{i+1}}{x_i}\right|^p + \dots + \left|\frac{x_n}{x_i}\right|^p\right)^{\frac{1}{p}} = 1 \tag{1.40}$$

vì đại lượng trong dấu ngoặc đơn không vượt quá $n$, ta sẽ có:

$$\lVert\mathbf{x}\rVert_{\infty} \triangleq \lim_{p\to\infty}\lVert\mathbf{x}\rVert_p = |x_i| = \max_{j=1,2,\dots,n} |x_j| \tag{1.41}$$

### 1.14.2 Chuẩn Frobenius của ma trận

Với một ma trận $\mathbf{A} \in \mathbb{R}^{m\times n}$, chuẩn thường được dùng nhất là chuẩn Frobenius, ký hiệu là $\lVert\mathbf{A}\rVert_F$ là căn bậc hai của tổng bình phương tất cả các phần tử của ma trận đó.

$$\lVert\mathbf{A}\rVert_F = \sqrt{\sum_{i=1}^m\sum_{j=1}^n a_{ij}^2}$$

Chú ý rằng $\ell_2$ norm $\lVert\mathbf{A}\rVert_2$ là một norm khác của ma trận, không phổ biến bằng Frobenius norm. Bạn đọc có thể xem $\ell_2$ norm của ma trận trong Phụ lục A.

### 1.14.3 Vết của ma trận

*Vết* (*trace*) của một ma trận vuông là tổng tất cả cả phần tử trên đường chéo chính của nó.

Vết của một ma trận được $\mathbf{A}$ được ký hiệu là $\text{trace}(\mathbf{A})$. Hàm số trace xác định trên tập các ma trận vuông được sử dụng rất nhiều trong tối ưu vì những tính chất đẹp của nó.

Các tính chất quan trọng của hàm trace, với giả sử rằng các ma trận trong hàm trace là vuông và các phép nhân ma trận thực hiện được:

- Một ma trận vuông bất kỳ và chuyển vị của nó có trace bằng nhau $\text{trace}(\mathbf{A}) = \text{trace}(\mathbf{A}^T)$. Việc này khá hiển nhiên vì phép chuyển vị không làm thay đổi các phần tử trên đường chéo chính của một ma trận.

- *trace của một tổng bằng tổng các trace*: $\text{trace}(\sum_{i=1}^k \mathbf{A}_i) = \sum_{i=1}^k \text{trace}(\mathbf{A}_i)$.

- $\text{trace}(k\mathbf{A}) = k\text{trace}(\mathbf{A})$ với $k$ là một số vô hướng bất kỳ.

- $\text{trace}(\mathbf{A}) = \sum_{i=1}^n \lambda_i$ với $\mathbf{A}$ là một ma trận vuông và $\lambda_i, i = 1, 2, \dots, n$ là toàn bộ các trị riêng của nó, có thể phức hoặc lặp. Việc chứng minh tính chất này có thể được dựa trên ma trận đặc trưng của $\mathbf{A}$ và định lý Viète.

- $\text{trace}(\mathbf{AB}) = \text{trace}(\mathbf{BA})$. Đẳng thức này được suy ra từ việc đa thức đặc trưng của $\mathbf{AB}$ và $\mathbf{BA}$ là như nhau. Bạn đọc cũng có thể chứng minh bằng cách tính trực tiếp các phần tử trên đường chéo chính của $\mathbf{AB}$ và $\mathbf{BA}$.

- $\text{trace}(\mathbf{ABC}) = \text{trace}(\mathbf{BCA})$ nhưng $\text{trace}(\mathbf{ABC})$ không đồng nhất với $\text{trace}(\mathbf{ACB})$.

- Nếu $\mathbf{X}$ là một ma trận khả nghịch cùng chiều với $\mathbf{A}$:

$$\text{trace}(\mathbf{XAX}^{-1}) = \text{trace}(\mathbf{X}^{-1}\mathbf{XA}) = \text{trace}(\mathbf{A}) \tag{1.42}$$

- $\lVert\mathbf{A}\rVert_F^2 = \text{trace}(\mathbf{A}^T\mathbf{A}) = \text{trace}(\mathbf{A}\mathbf{A}^T)$ với $\mathbf{A}$ là một ma trận bất kỳ. Từ đây ta cũng suy ra $\text{trace}(\mathbf{A}\mathbf{A}^T) \geq 0$ với mọi ma trận $\mathbf{A}$.
