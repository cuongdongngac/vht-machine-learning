---
title: "Chương 24: Bài toán tối ưu lồi"
description: "Chương 24: Bài toán tối ưu lồi — bài toán tối ưu tổng quát, tối ưu lồi, điều kiện tối ưu cho hàm mục tiêu khả vi, Linear Programming, Quadratic Programming, Geometric Programming và thực hành CVXOPT."
---

# Chương 24: Bài toán tối ưu lồi

## 24.1 Giới thiệu {#gioi-thieu}

Chúng ta cùng bắt đầu bài viết bằng ba bài toán tối ưu khá gần với thực tế.

### 24.1.1 Bài toán nhà xuất bản

**Bài toán:** Một nhà xuất bản (NXB) nhận được đơn hàng 600 bản của cuốn “Machine Learning cơ bản” tới Thái Bình và 400 bản tới Hải Phòng. NXB đó có 800 cuốn ở kho Nam Định và 700 cuốn ở kho Hải Dương. Giá chuyển phát một cuốn sách từ Nam Định tới Thái Bình là 50,000 VND (50k), tới Hải Phòng là 100k. Giá chuyển phát một cuốn từ Hải Dương tới Thái Bình là 150k, trong khi tới Hải Phòng chỉ là 40k. Hỏi để tốn ít chi phí chuyển phát nhất, công ty đó nên phân phối mỗi kho chuyển bao nhiêu cuốn tới mỗi địa điểm?

**Phân tích**

Để cho đơn giản, ta xây dựng bảng số lượng chuyển sách từ nguồn tới đích như sau:

| Nguồn | Đích | Đơn giá ($\times 10\text{k}$) | Số lượng |
| :--- | :--- | :---: | :---: |
| Nam Định | Thái Bình | $5$ | $x$ |
| Nam Định | Hải Phòng | $10$ | $y$ |
| Hải Dương | Thái Bình | $15$ | $z$ |
| Hải Dương | Hải Phòng | $4$ | $t$ |

Tổng chi phí (objective function) sẽ là $f(x, y, z, t) = 5x + 10y + 15z + 4t$. Các điều kiện ràng buộc (constraints) viết dưới dạng biểu thức toán học là:

- Chuyển 600 cuốn tới Thái Bình: $x + z = 600$.
- Chuyển 400 cuốn tới Hải Phòng: $y + t = 400$.
- Lấy từ kho Nam Định không quá 800: $x + y \le 800$.
- Lấy từ kho Hải Dương không quá 700: $z + t \le 700$.
- $x, y, z, t$ là các số tự nhiên. Ràng buộc là số tự nhiên sẽ khiến cho bài toán rất khó giải nếu số lượng biến là lớn. Với bài toán này, giả sử rằng $x, y, z, t$ là các số thực dương. Nghiệm tìm được sẽ được làm tròn tới số tự nhiên gần nhất.

Vậy ta cần giải bài toán tối ưu sau đây:

**Bài toán NXB**[^1]

$$
\begin{aligned}
(x, y, z, t) ={} &\arg\min_{x,y,z,t} 5x + 10y + 15z + 4t \\
\text{thoả mãn: } &x + z = 600 \\
&y + t = 400 \\
&x + y \le 800 \\
&z + t \le 700 \\
&x, y, z, t \ge 0
\end{aligned} \tag{24.1}
$$

Nhận thấy rằng hàm mục tiêu (objective function) là một hàm tuyến tính của các biến $x, y, z, t$. Các điều kiện ràng buộc đều có dạng siêu phẳng hoặc nửa không gian, đều là các *ràng buộc tuyến tính* (*linear constraints*). Bài toán tối ưu với cả *objective function* và *constraints* đều là tuyến tính được gọi là *quy hoạch tuyến tính* (**linear programming (LP)**). Dạng tổng quát và cách thức lập trình để giải một bài toán thuộc loại này sẽ được cho trong phần sau của chương này.

### 24.1.2 Bài toán canh tác

**Bài toán:** Một anh nông dân có tổng cộng 10ha (10 hecta) đất canh tác. Anh dự tính trồng cà phê và hồ tiêu trên diện tích đất này với tổng chi phí cho việc trồng này là không quá 16T (triệu đồng). Chi phí để trồng cà phê là 2T cho 1ha, để trồng hồ tiêu là 1T/ha. Thời gian trồng cà phê là 1 ngày/ha và hồ tiêu là 4 ngày/ha; trong khi anh chỉ có thời gian tổng cộng là 32 ngày. Sau khi trừ tất cả các chi phí (bao gồm chi phí trồng cây), mỗi ha cà phê mang lại lợi nhuận 5T, mỗi ha hồ tiêu mang lại lợi nhuận 3T. Hỏi anh phải *quy hoạch* như thế nào để tối đa lợi nhuận?

**Phân tích**

Gọi $x$ và $y$ lần lượt là số ha cà phê và hồ tiêu mà anh nông dân nên trồng. Lợi nhuận anh ấy thu được là $f(x, y) = 5x + 3y$ (triệu đồng). Đây chính là hàm mục tiêu của bài toán. Các ràng buộc trong bài toán này được viết dưới dạng:

- Tổng diện tích trồng không vượt quá 10ha: $x + y \le 10$.
- Tổng chi phí trồng không vượt quá 16T: $2x + y \le 16$.
- Tổng thời gian trồng không vượt quá 32 ngày: $x + 4y \le 32$.
- Diện tích cà phê và hồ tiêu là các số không âm: $x, y \ge 0$.

Vậy ta có bài toán tối ưu sau đây:

**Bài toán canh tác**

$$
\begin{aligned}
(x, y) ={} &\arg\max_{x,y} 5x + 3y \\
\text{thoả mãn: } &x + y \le 10 \\
&2x + y \le 16 \\
&x + 4y \le 32 \\
&x, y \ge 0
\end{aligned} \tag{24.2}
$$

Bài toán này yêu cầu *tối đa hàm mục tiêu* thay vì tối thiểu nó. Việc chuyển bài toán này về bài toán *tối thiểu* có thể được thực hiện đơn giản bằng cách đổi dấu hàm mục tiêu. Khi đó hàm mục tiêu vẫn là tuyến tính, các ràng buộc là tuyến tính, ta lại có một bài toán **linear programming** nữa. <FigRef figs="24.1">Hình 24.1</FigRef> minh hoạ nghiệm cho bài toán canh tác.

<figure id="fig-24-1">
  <img src="/figures/ch24/fig-24-1.jpg" alt="Hình 24.1 Minh hoạ nghiệm cho bài toán canh tác">
  <figcaption><strong>Hình 24.1:</strong> Minh hoạ nghiệm cho bài toán canh tác. Phần ngũ giác màu xám thể hiện tập hợp các điểm thoả mãn các ràng buộc. Các đường nét đứt thể hiện các đường đồng mức của hàm mục tiêu với màu càng đỏ tương ứng với giá trị càng cao. Nghiệm tìm được chính là điểm màu xanh, là giao điểm của hình ngũ giác xám và đường đồng mức ứng với giá trị cao nhất.</figcaption>
</figure>

Vùng màu xám có dạng *polyhedron* (trong trường hợp này là đa giác) chính là tập hợp các điểm thoả mãn các ràng buộc. Các đường nét đứt có màu chính là các đường *đồng mức* (*level set*) của hàm mục tiêu $5x + 3y$, mỗi đường ứng với một giá trị khác nhau với màu càng đỏ ứng với giá trị càng cao. Một cách trực quan, nghiệm của bài toán có thể tìm được bằng cách di chuyển đường nét đứt màu xanh về phía bên phải (phía làm cho giá trị của hàm mục tiêu lớn hơn) đến khi nó không còn điểm chung với phần đa giác màu xám nữa.

Có thể nhận thấy nghiệm của bài toán chính là điểm màu xanh là giao điểm của hai đường thẳng $x + y = 10$ và $2x + y = 16$. Giải hệ phương trình này ta có $x^* = 6$ và $y^* = 4$. Tức anh nông dân nên trồng 6ha cà phê và 4ha hồ tiêu. Lúc đó lợi nhuận thu được là $5x^* + 3y^* = 42$ triệu đồng, trong khi anh chỉ mất thời gian là 22 ngày. Trong khi đó, nếu trồng toàn bộ hồ tiêu trong 32 ngày, tức 8ha, anh chỉ thu được 24 triệu đồng.

Với các bài toán tối ưu có nhiều biến hơn và nhiều ràng buộc hơn, sẽ rất khó để minh hoạ và tìm nghiệm như cách này. Chúng ta cần có một công cụ hiệu quả hơn, tốt nhất là nghiệm có thể tìm được bằng cách lập trình.

### 24.1.3 Bài toán đóng thùng

**Bài toán:** Một công ty phải chuyển $400\text{ m}^3$ cát tới địa điểm xây dựng ở bên kia sông bằng cách thuê một chiếc xà lan. Ngoài chi phí vận chuyển một lượt đi về là 100k của chiếc xà lan, công ty đó phải thiết kế một thùng hình hộp chữ nhật đặt trên xà lan để đựng cát. Chiếc thùng này không cần nắp, chi phí cho các mặt xung quanh là $\text{1T/m}^2$, cho mặt đáy là $\text{2T/m}^2$. Hỏi kích thước của chiếc thùng đó như thế nào để tổng chi phí vận chuyển là nhỏ nhất. Để cho đơn giản, giả sử cát chỉ được đổ ngang hoặc thấp hơn với phần trên của thành thùng, không có ngọn. Giả sử thêm rằng xà lan *rộng vô hạn* và chứa được sức nặng vô hạn, giả sử này khiến bài toán dễ giải hơn.

**Phân tích**

Giả sử chiếc thùng cần làm có chiều dài, chiều rộng, chiều cao lần lượt là $x, y, z$ (m). Thể tích của thùng là $xyz$ (đơn vị là $\text{m}^3$). Có hai loại chi phí:

- *Chi phí thuê xà lan*. Số chuyến xà lan phải thuê là $\frac{400}{xyz}$ (ta hãy tạm giả sử rằng đây là một số tự nhiên, việc làm tròn này sẽ không thay đổi kết quả đáng kể vì chi phí vận chuyển một chuyến là nhỏ so với chi phí làm thùng). Số tiền phải trả cho xà lan sẽ là $0.1\frac{400}{xyz} = \frac{40}{xyz} = 40x^{-1}y^{-1}z^{-1}$ ($0.1$ ở đây là $0.1$ triệu đồng).
- *Chi phí làm thùng*. Diện tích xung quanh của thùng là $2(x + y)z$. Diện tích đáy là $xy$. Vậy tổng chi phí làm thùng là $2(x + y)z + 2xy = 2(xy + yz + zx)$.

Tổng toàn bộ chi phí là $f(x, y, z) = 40x^{-1}y^{-1}z^{-1} + 2(xy + yz + zx)$. Điều kiện ràng buộc duy nhất là kích thước thùng phải là các số dương. Vậy ta có bài toán tối ưu sau đây.

**Bài toán vận chuyển:**

$$
\begin{aligned}
(x, y, z) ={} &\arg\min_{x,y,z} 40x^{-1}y^{-1}z^{-1} + 2(xy + yz + zx) \\
\text{thoả mãn: } &x, y, z > 0
\end{aligned} \tag{24.3}
$$

Bài toán này thuộc loại **geometric programming (GP)**. Định nghĩa của GP và cách dùng công cụ tối ưu sẽ được trình bày trong phần sau của chương.

*Nhận thấy rằng bài này hoàn toàn có thể dùng bất đẳng thức Cauchy để giải được, nhưng chúng ta muốn một lời giải cho bài toán tổng quát sao cho có thể lập trình được.*

(Lời giải:

$$f(x, y, z) = \frac{20}{xyz} + \frac{20}{xyz} + 2xy + 2yz + 2zx \ge 5\sqrt[5]{3200}$$

dấu bằng xảy ra khi và chỉ khi $x = y = z = \sqrt[5]{10}$.)

Nếu có các ràng buộc về kích thước của thùng và trọng lượng mà xà lan tải được thì có thể tìm được lời giải đơn giản như thế này không?

Những bài toán trên đây đều là các bài toán tối ưu. Chính xác hơn nữa, chúng đều là các bài toán tối ưu lồi (*convex optimization problems*) như các bạn sẽ thấy ở phần sau của chương. Trước hết, chúng ta cần hiểu các khái niệm về các *bài toán tối ưu lồi convex optimization problems* và tại sao chúng lại quan trọng.

## 24.2 Nhắc lại bài toán tối ưu {#nhac-lai-bai-toan-toi-uu}

### 24.2.1 Các khái niệm cơ bản

Bài toán tối ưu ở dạng tổng quát:

$$
\begin{aligned}
\mathbf{x}^* ={} &\arg\min_{\mathbf{x}} f_0(\mathbf{x}) \\
\text{thoả mãn: } &f_i(\mathbf{x}) \le 0, \quad i = 1, 2, \dots, m \\
&h_j(\mathbf{x}) = 0, \quad j = 1, 2, \dots, p
\end{aligned} \tag{24.4}
$$

Phát biểu bằng lời: Tìm giá trị của biến $\mathbf{x}$ để tối thiểu hàm $f_0(\mathbf{x})$ trong số các giá trị của $\mathbf{x}$ thoả mãn các điều kiện ràng buộc. Ta có bảng các khái niệm và ký hiệu trong bài toán tối ưu bằng cả tiếng Anh và tiếng Việt như trong Bảng 24.1.

**Bảng 24.1:** Bảng các thuật ngữ và ký hiệu trong các bài toán tối ưu.

| Ký hiệu | Tiếng Anh | Tiếng Việt |
| :---: | :--- | :--- |
| $\mathbf{x} \in \mathbb{R}^n$ | optimization variable | biến tối ưu |
| $f_0 : \mathbb{R}^n \to \mathbb{R}$ | objective/loss/cost/function | hàm mục tiêu |
| $f_i(\mathbf{x}) \le 0$ | inequality constraint | bất đẳng thức ràng buộc |
| $f_i : \mathbb{R}^n \to \mathbb{R}$ | inequality constraint function | hàm bất đẳng thức ràng buộc |
| $h_j(\mathbf{x}) = 0$ | equality constraint | đẳng thức ràng buộc |
| $h_j : \mathbb{R}^n \to \mathbb{R}$ | equality constraint function | hàm đẳng thức ràng buộc |
| $\mathcal{D} = \bigcap_{i=0}^m \mathbf{dom}\,f_i \cap \bigcap_{j=1}^p \mathbf{dom}\,h_j$ | domain | tập xác định |

Ngoài ra,

- Khi $m = p = 0$, bài toán (24.4) được gọi là *bài toán tối ưu không ràng buộc* (*unconstrained optimization problem*).
- $\mathcal{D}$ là tập xác định, tức giao của tất cả các tập xác định của mọi hàm số xuất hiện trong bài toán. Tập hợp các điểm thoả mãn mọi điều kiện ràng buộc, thông thường, là một tập con của $\mathcal{D}$ được gọi là *feasible set* hoặc *constraint set*. Khi *feasible set* là một tập rỗng thì ta nói bài toán tối ưu (24.4) là *infeasible* (vô nghiệm). Nếu một điểm nằm trong *feasible set*, ta gọi điểm đó là *feasible*.
- *Optimal value* (*giá trị tối ưu*) của bài toán tối ưu (24.4) được định nghĩa là:

  $$p^* = \inf \{f_0(\mathbf{x}) \mid f_i(\mathbf{x}) \le 0, i = 1, \dots, m; h_j(\mathbf{x}) = 0, j = 1, \dots, p\}$$

  trong đó $\inf$ là viết tắt của hàm infimum. $p^*$ có thể nhận các giá trị $\pm\infty$. Nếu bài toán là *infeasible*, tức không có điểm nào thoả mãn tất cả các ràng buộc, ta coi $p^* = +\infty$. Nếu hàm mục tiêu không bị chặn dưới (*unbounded below*) trong tập xác định, ta coi $p^* = -\infty$.

### 24.2.2 Optimal và locally optimal points

Một điểm $\mathbf{x}^*$ được gọi là một điểm *optimal point* (*điểm tối ưu*), hoặc là *nghiệm* của bài toán (24.4) nếu $\mathbf{x}^*$ là *feasible* và $f_0(\mathbf{x}^*) = p^*$. Tập hợp tất cả các *optimal point* được gọi là *optimal set*. Nếu *optimal set* là một tập *không* rỗng, ta nói bài toán (24.4) là *giải được* (*solvable*). Ngược lại, nếu *optimal set* là một tập rỗng, ta nói *optimal value* là *không thể đạt được* (*not attained/not achieved*).

Ví dụ: xét hàm mục tiêu $f(x) = 1/x$ với ràng buộc $x > 0$. *Optimal value* của bài toán này là $p^* = 0$ nhưng *optimal set* là một tập rỗng vì không có giá trị nào của $x$ để hàm mục tiêu đạt giá trị $0$. Lúc này ta nói *giá trị tối ưu* là *không đạt được*.

Với hàm một biến, một điểm là *cực tiểu* của hàm số nếu tại đó, hàm số đạt giá trị nhỏ nhất trong một lân cận (và lân cận này thuộc tập xác định của hàm số). Trong không gian một chiều, *lân cận* của một điểm được hiểu là tập các điểm cách điểm đó một khoảng rất nhỏ. Trong không gian nhiều chiều, ta gọi một điểm $\mathbf{x}$ là *locally optimal* nếu tồn tại một giá trị $R > 0$ sao cho:

$$
\begin{aligned}
f_0(\mathbf{x}) = \inf\{f_0(\mathbf{z}) \mid &f_i(\mathbf{z}) \le 0, i = 1, \dots, m, \\
&h_j(\mathbf{z}) = 0, j = 1, \dots, p, \|\mathbf{z} - \mathbf{x}\|_2 \le R\}
\end{aligned} \tag{24.5}
$$

Nếu một điểm *feasible* $\mathbf{x}$ thoả mãn $f_i(\mathbf{x}) = 0$, ta nói rằng bất đẳng thức ràng buộc thứ $i : f_i(\mathbf{x}) = 0$ là *active*. Nếu $f_i(\mathbf{x}) < 0$, ta nói rằng ràng buộc này là *inactive* tại $\mathbf{x}$.

### 24.2.3 Một vài lưu ý

Mặc dù trong định nghĩa bài toán tối ưu (24.4) là cho bài toán *tối thiểu hàm mục tiêu* với các ràng buộc thoả mãn các điều kiện nhỏ hơn hoặc bằng 0, các bài toán tối ưu với *tối đa hàm mục tiêu* và điều kiện ràng buộc ở dạng khác đều có thể đưa về được dạng này:

- $\max f_0(\mathbf{x}) \Leftrightarrow \min -f_0(\mathbf{x})$.
- $f_i(\mathbf{x}) \le g(\mathbf{x}) \Leftrightarrow f_i(\mathbf{x}) - g(\mathbf{x}) \le 0$.
- $f_i(\mathbf{x}) \ge 0 \Leftrightarrow -f_i(\mathbf{x}) \le 0$.
- $a \le f_i(\mathbf{x}) \le b \Leftrightarrow f_i(\mathbf{x}) - b \le 0$ và $a - f_i(\mathbf{x}) \le 0$.
- $f_i(\mathbf{x}) \le 0 \Leftrightarrow f_i(\mathbf{x}) + s_i = 0$ và $s_i \ge 0$. $s_i$ được gọi là *slack variable*. Phép biến đổi đơn giản này trong nhiều trường hợp lại tỏ ra hiệu quả vì bất đẳng thức $s_i \ge 0$ thường dễ giải quyết hơn là $f_i(\mathbf{x}) \le 0$.

## 24.3 Bài toán tối ưu lồi {#bai-toan-toi-uu-loi}

Trong toán tối ưu, chúng ta đặc biệt quan tâm tới những bài toán mà hàm mục tiêu là một hàm lồi, và *feasible set* cũng là một tập lồi.

### 24.3.1 Định nghĩa

<CalloutBox type="definition" title="Định nghĩa 24.1: Bài toán tối ưu lồi">

Một *bài toán tối ưu lồi* (*convex optimization problem*) là một bài toán tối ưu có dạng

$$
\begin{aligned}
\mathbf{x}^* ={} &\arg\min_{\mathbf{x}} f_0(\mathbf{x}) \\
\text{thoả mãn: } &f_i(\mathbf{x}) \le 0, \quad i = 1, 2, \dots, m \\
&h_j(\mathbf{x}) = \mathbf{a}_j^T\mathbf{x} - b_j = 0, \quad j = 1, \dots, p
\end{aligned} \tag{24.6}
$$

trong đó $f_0, f_1, \dots, f_m$ là các hàm lồi.

</CalloutBox>

So với bài toán tối ưu (24.4), bài toán tối ưu lồi (24.6) có thêm ba điều kiện nữa:

- *Hàm mục tiêu* là một *hàm lồi*.
- Các hàm bất đẳng thức ràng buộc $f_i$ là các hàm lồi.
- Hàm đẳng thức ràng buộc $h_j$ là *affine*.

Một vài nhận xét:

- Tập hợp các điểm thoả mãn $h_j(\mathbf{x}) = 0$ là một tập lồi vì nó có dạng một *hyperplane*.
- Khi $f_i$ là một *hàm lồi* thì tập hợp các điểm thoả mãn $f_i(\mathbf{x}) \le 0$ chính là $0$–sublevel set của $f_i$ và là một tập lồi.
- Như vậy, tập hợp các điểm thoả mãn mọi điều kiện ràng buộc chính là giao điểm của các tập lồi, vì vậy nó là một tập lồi.

<CalloutBox type="note">

*Trong bài toán tối ưu lồi, ta tối thiểu một hàm mục tiêu lồi trên một tập lồi.*

</CalloutBox>

### 24.3.2 Local optimum của bài toán tối ưu lồi chính là global optimum của nó

Tính chất quan trọng nhất của bài toán tối ưu lồi chính là mọi điểm *locally optimal point* chính là một điểm *(globally) optimal point* (điểm cực tiểu chính là nghiệm của bài toán). Việc này có thể chứng minh bằng phản chứng. Gọi $\mathbf{x}_0$ là một điểm *locally optimal*:

$$f_0(\mathbf{x}_0) = \inf\{f_0(\mathbf{x}) \mid \mathbf{x} \in \text{feasible set}, \|\mathbf{x} - \mathbf{x}_0\|_2 \le R\}$$

với $R > 0$ nào đó. Giả sử $\mathbf{x}_0$ không phải là một điểm *globally optimal*, tức tồn tại một điểm *feasible* $\mathbf{y}$ sao cho $f_0(\mathbf{y}) < f_0(\mathbf{x}_0)$ (hiển nhiên rằng $\mathbf{y}$ không nằm trong lân cận đang xét). Ta có thể tìm được $\theta \in [0, 1]$ đủ nhỏ sao cho $\mathbf{z} = (1 - \theta)\mathbf{x}_0 + \theta\mathbf{y}$ nằm trong lân cận của $\mathbf{x}_0$, tức $\|\mathbf{z} - \mathbf{x}_0\|_2 < R$. Việc này có được vì feasible set là một tập lồi. Hơn nữa, vì *hàm mục tiêu* $f_0$ là một hàm lồi, ta có

$$
\begin{align}
f_0(\mathbf{z}) &= f_0((1 - \theta)\mathbf{x}_0 + \theta\mathbf{y}) \tag{24.7} \\
&\le (1 - \theta)f_0(\mathbf{x}_0) + \theta f_0(\mathbf{y}) \tag{24.8} \\
&< (1 - \theta)f_0(\mathbf{x}_0) + \theta f_0(\mathbf{x}_0) = f_0(\mathbf{x}_0) \tag{24.9}
\end{align}
$$

điều này mâu thuẫn với giả thiết $\mathbf{x}_0$ là một điểm cực tiểu. Vậy giả sử sai, tức $\mathbf{x}_0$ chính là *globally optimal point* và ta có điều phải chứng minh. <span class="qed">$\square$</span>

Chứng minh bằng lời: giả sử một điểm cực tiểu không phải là điểm làm cho hàm số đạt giá trị nhỏ nhất. Với điều kiện *feasible set* và *hàm mục tiêu* là lồi, ta luôn tìm được một điểm khác trong lân cận của điểm cực tiểu đó sao cho giá trị của hàm mục tiêu tại điểm mới này nhỏ hơn giá trị của hàm mục tiêu tại điểm cực tiểu. Sự mâu thuẫn này chỉ ra rằng với một bài toán tối ưu lồi, điểm cực tiểu phải là điểm làm cho hàm số đạt giá trị nhỏ nhất.

### 24.3.3 Điều kiện tối ưu cho hàm mục tiêu khả vi

Nếu hàm mục tiêu $f_0$ là khả vi, theo first-order condition, với mọi $\mathbf{x}, \mathbf{y} \in \mathbf{dom}\,f_0$, ta có:

$$f_0(\mathbf{x}) \ge f_0(\mathbf{x}_0) + \nabla f_0(\mathbf{x}_0)^T(\mathbf{x} - \mathbf{x}_0) \tag{24.10}$$

Đặt $\mathcal{X}$ là *feasible set*. **Điều kiện cần và đủ** để một điểm $\mathbf{x}_0 \in \mathcal{X}$ là *optimal point* là:

$$\nabla f_0(\mathbf{x}_0)^T(\mathbf{x} - \mathbf{x}_0) \ge 0, \quad \forall \mathbf{x} \in \mathcal{X} \tag{24.11}$$

Phần chứng minh cho điều kiện này được bỏ qua, bạn đọc có thể tìm trong trang 139–140 của cuốn Convex Optimization [BV04].

Điều này chỉ ra rằng nếu $\nabla f_0(\mathbf{x}_0) = 0$ thì $\mathbf{x}_0$ chính là một điểm optimal của bài toán. Nếu $\nabla f_0(\mathbf{x}_0) \ne 0$, nghiệm của bài toán sẽ phải nằm trên biên của feasible set. Thật vậy, quan sát <FigRef figs="24.2">Hình 24.2</FigRef>, điều kiện này nói rằng nếu $\mathbf{x}_0$ là một điểm optimal thì với mọi $\mathbf{x} \in \mathcal{X}$, vector đi từ $\mathbf{x}_0$ tới $\mathbf{x}$ hợp với vector $-\nabla f_0(\mathbf{x}_0)$ một góc tù. Nói cách khác, nếu ta vẽ mặt tiếp tuyến của hàm mục tiêu tại $\mathbf{x}_0$ thì mọi điểm feasible nằm về một phía so với mặt tiếp tuyến này. Điều này chỉ ra rằng $\mathbf{x}_0$ phải nằm trên biên của feasible set $\mathcal{X}$. Hơn nữa, feasible set nằm về phía làm cho hàm mục tiêu đạt giá trị cao hơn $f_0(\mathbf{x}_0)$. Mặt tiếp tuyến này chính là *supporting hyperplane* của feasible set tại điểm $\mathbf{x}_0$. Nhắc lại rằng khi vẽ các level set, chúng ta dùng màu lam để chỉ giá trị nhỏ, màu đỏ để chỉ giá trị lớn của hàm.

<figure id="fig-24-2">
  <img src="/figures/ch24/fig-24-2.jpg" alt="Hình 24.2 Biểu diễn hình học của điều kiện tối ưu cho hàm mục tiêu khả vi">
  <figcaption><strong>Hình 24.2:</strong> Biểu diễn hình học của điều kiện tối ưu cho hàm mục tiêu khả vi. Các đường nét đứt có màu tương ứng với các level sets (đường đồng mức).</figcaption>
</figure>

(Một mặt phẳng đi qua một điểm trên biên của một tập hợp sao cho mọi điểm trong tập hợp đó nằm về một phía (hoặc nằm trên) so với mặt phẳng đó được gọi là một *siêu phẳng hỗ trợ* (*supporting hyperplane*). Nếu một tập hợp là *lồi*, tồn tại *supporting hyperplane* tại mọi điểm trên biên của nó.)

### 24.3.4 Giới thiệu thư viện CVXOPT

CVXOPT là một thư viện miễn phí trên Python đi kèm với cuốn sách Convex Optimization. Hướng dẫn cài đặt, tài liệu hướng dẫn, và các ví dụ mẫu của thư viện này cũng có đầy đủ trên trang web CVXOPT (<http://cvxopt.org/>). Trong phần còn lại của chương, chúng ta sẽ thảo luận ba bài toán cơ bản trong convex optimization: linear programming, quadratic programming, và geometric programming. Chúng ta sẽ cùng lập trình để giải các ví dụ đã nêu ở phần đầu bài viết dựa trên thư viện CVXOPT này.

## 24.4 Linear programming {#linear-programming}

Chúng ta cùng bắt đầu với lớp các bài toán đơn giản nhất trong convex optimization - linear programming (LP). Trong đó, hàm mục tiêu $f_0(.)$ và các hàm bất đẳng thức ràng buộc $f_i(.), i = 1, \dots, m$ đều là các hàm *affine*.

### 24.4.1 Dạng tổng quát của linear programming

<CalloutBox type="definition" title="Dạng tổng quát (general form) của linear programming">

$$
\begin{aligned}
\mathbf{x} ={} &\arg\min_{\mathbf{x}} \mathbf{c}^T\mathbf{x} + d \\
\text{thoả mãn: } &\mathbf{Gx} \preceq \mathbf{h} \\
&\mathbf{Ax} = \mathbf{b}
\end{aligned} \tag{24.12}
$$

*Trong đó $\mathbf{G} \in \mathbb{R}^{m \times n}, \mathbf{h} \in \mathbb{R}^m, \mathbf{A} \in \mathbb{R}^{p \times n}, \mathbf{b} \in \mathbb{R}^p, \mathbf{c}, \mathbf{x} \in \mathbb{R}^n$ và $d \in \mathbb{R}$.*

</CalloutBox>

Số vô hướng $d$ chỉ làm thay đổi giá trị của hàm mục tiêu mà không làm thay đổi nghiệm của bài toán nên có thể được lược bỏ. Nhắc lại rằng ký hiệu $\preceq$ nghĩa là mỗi phần tử trong vector ở vế trái nhỏ hơn hoặc bằng phần tử tương ứng trong vector ở vế phải. Chú ý rằng nhiều bất đẳng thức dạng $\mathbf{g}_i\mathbf{x} \le h_i$, với $\mathbf{g}_i$ là các vector hàng, có thể viết gộp dưới dạng $\mathbf{Gx} \preceq \mathbf{h}$ trong đó mỗi hàng của $\mathbf{G}$ ứng với một $\mathbf{g}_i$, mỗi phần tử của $\mathbf{h}$ tương ứng với một $h_i$.

### 24.4.2 Dạng tiêu chuẩn của linear programming

Trong dạng tiêu chuẩn (*standard form*) LP, các bất đẳng thức ràng buộc chỉ là điều kiện các nghiệm có thành phần không âm.

<CalloutBox type="definition" title="Dạng tiêu chuẩn của linear programming">

$$
\begin{aligned}
\mathbf{x} ={} &\arg\min_{\mathbf{x}} \mathbf{c}^T\mathbf{x} \\
\text{thoả mãn: } &\mathbf{Ax} = \mathbf{b} \\
&\mathbf{x} \succeq \mathbf{0}
\end{aligned} \tag{24.13}
$$

</CalloutBox>

Dạng tổng quát (24.12) có thể được đưa về dạng tiêu chuẩn (24.13) bằng cách đặt thêm biến *slack* $\mathbf{s}$.

$$
\begin{aligned}
\mathbf{x} ={} &\arg\min_{\mathbf{x},\mathbf{s}} \mathbf{c}^T\mathbf{x} \\
\text{thoả mãn: } &\mathbf{Ax} = \mathbf{b} \\
&\mathbf{Gx} + \mathbf{s} = \mathbf{h} \\
&\mathbf{s} \succeq \mathbf{0}
\end{aligned} \tag{24.14}
$$

Tiếp theo, nếu ta biểu diễn $\mathbf{x}$ dưới dạng hiệu của hai vector mà thành phần của nó đều không âm, tức: $\mathbf{x} = \mathbf{x}^+ - \mathbf{x}^-$, với $\mathbf{x}^+, \mathbf{x}^- \succeq 0$. Ta có thể tiếp tục viết lại (24.14) dưới dạng:

$$
\begin{aligned}
\mathbf{x} ={} &\arg\min_{\mathbf{x}^+,\mathbf{x}^-,\mathbf{s}} \mathbf{c}^T\mathbf{x}^+ - \mathbf{c}^T\mathbf{x}^- \\
\text{thoả mãn: } &\mathbf{Ax}^+ - \mathbf{Ax}^- = \mathbf{b} \\
&\mathbf{Gx}^+ - \mathbf{Gx}^- + \mathbf{s} = \mathbf{h} \\
&\mathbf{x}^+ \succeq \mathbf{0}, \mathbf{x}^- \succeq \mathbf{0}, \mathbf{s} \succeq \mathbf{0}
\end{aligned} \tag{24.15}
$$

Tới đây, bạn đọc có thể thấy rằng (24.15) có thể viết gọn lại như (24.13).

### 24.4.3 Minh hoạ bằng hình học của bài toán linear programming

Các bài toán LP có thể được minh hoạ như <FigRef figs="24.3">Hình 24.3</FigRef>. Điểm $\mathbf{x}_0$ chính là điểm làm cho hàm mục tiêu đạt giá trị nhỏ nhất, điểm $\mathbf{x}_1$ chính là điểm làm cho hàm mục tiêu đạt giá trị lớn nhất. Nghiệm của các bài toán LP, nếu có, thường là một điểm ở *đỉnh* của polyhedron feasible set hoặc là một *mặt* của polyhedron đó (trong trường hợp các đường level sets của hàm mục tiêu song song với mặt đó, và trên mặt đó, hàm mục tiêu đạt giá trị tối ưu).

<figure id="fig-24-3">
  <img src="/figures/ch24/fig-24-3.jpg" alt="Hình 24.3 Biểu diễn hình học của linear programming">
  <figcaption><strong>Hình 24.3:</strong> Biểu diễn hình học của linear programming.</figcaption>
</figure>

Tiếp theo, chúng ta sẽ dùng thư viện CVXOPT để giải các bài toán LP.

### 24.4.4 Giải LP bằng CVXOPT

Nhắc lại bài toán canh tác

$$
\begin{aligned}
(x, y) ={} &\arg\max_{x,y} 5x + 3y \\
\text{thoả mãn: } &x + y \le 10 \\
&2x + y \le 16 \\
&x + 4y \le 32 \\
&x, y \ge 0
\end{aligned} \tag{24.16}
$$

Các điều kiện ràng buộc có thể viết lại dưới dạng $\mathbf{Gx} \preceq \mathbf{h}$, trong đó

$$\mathbf{G} = \begin{bmatrix} 1 & 1 \\ 2 & 1 \\ 1 & 4 \\ -1 & 0 \\ 0 & -1 \end{bmatrix}, \quad \mathbf{h} = \begin{bmatrix} 10 \\ 16 \\ 32 \\ 0 \\ 0 \end{bmatrix}$$

Khi sử dụng CVXOPT, chúng ta lập trình như sau:

```python
from cvxopt import matrix, solvers
c = matrix([-5., -3.])  # since we need to maximize the objective funtion
G = matrix([[1., 2., 1., -1., 0.], [1., 1., 4., 0., -1.]])
h = matrix([10., 16., 32., 0., 0.])

solvers.options['show_progress'] = False
sol = solvers.lp(c, G, h)

print('Solution"')
print(sol['x'])
```

*Kết quả:*

```text
Solution:
[ 6.00e+00]
[ 4.00e+00]
```

Nghiệm này chính là nghiệm mà chúng ta đã tìm được trong phần đầu của bài viết dựa trên biểu diễn hình học.

Một vài lưu ý:

- Hàm `solvers.lp` của `cvxopt` giải bài toán (24.14).
- Trong bài toán của chúng ta, vì ta cần tìm giá trị lớn nhất nên ta phải đổi hàm mục tiêu về dạng $-5x - 3y$. Chính vì vậy mà `c = matrix([-5., -3.])`.
- Hàm `matrix` nhận đầu vào là một `list` (trong Python), `list` này thể hiện một vector cột. Nếu muốn biểu diễn một ma trận, đầu vào của `matrix` là một `list` của `list`, trong đó mỗi `list` bên trong thể hiện một vector cột của ma trận đó.
- Các hằng số trong bài toán cần ở dạng số thực. Nếu chúng là các số nguyên, ta cần thêm dấu `.` vào sau các số đó để thể hiện đó là số thực.
- Với đẳng thức ràng buộc $\mathbf{Ax} = \mathbf{b}$, `solvers.lp` lấy giá trị mặc định của `A` và `b` là `None`, tức nếu không khai báo thì nghĩa là không có đẳng thức ràng buộc nào.

Với các tuỳ chọn khác, bạn đọc có thể tìm trong tài liệu của CVXOPT (<https://goo.gl/q5CZmz>). Việc giải Bài toán NXB bằng CVXOPT xin nhường lại cho bạn đọc.

## 24.5 Quadratic programming {#quadratic-programming}

### 24.5.1 Bài toán quadratic programming

Một dạng bài toán convex optimization phổ biến khác là *quadratic programming* (QP). Khác biệt duy nhất của QP so với LP là hàm mục tiêu có *dạng toàn phương* (*quadratic form*).

<CalloutBox type="definition" title="Quadratic Programming">

$$
\begin{aligned}
\mathbf{x} ={} &\arg\min_{\mathbf{x}} \frac{1}{2}\mathbf{x}^T\mathbf{Px} + \mathbf{q}^T\mathbf{x} + \mathbf{r} \\
\text{thoả mãn: } &\mathbf{Gx} \preceq \mathbf{h} \\
&\mathbf{Ax} = \mathbf{b}
\end{aligned} \tag{24.17}
$$

*Trong đó $\mathbf{P}$ là một ma trận vuông nửa xác định dương bậc $n$, $\mathbf{G} \in \mathbb{R}^{m \times n}, \mathbf{A} \in \mathbb{R}^{p \times n}$.*

</CalloutBox>

Điều kiện nửa xác định dương của $\mathbf{P}$ để đảm bảo rằng hàm mục tiêu là convex. Trong QP, một hàm quadratic lồi được tối thiểu trên một *polyhedron* (Xem <FigRef figs="24.4">Hình 24.4</FigRef>). LP chính là một trường hợp đặc biệt của QP với $\mathbf{P} = \mathbf{0}$.

<figure id="fig-24-4">
  <img src="/figures/ch24/fig-24-4.jpg" alt="Hình 24.4 Biểu diễn hình học của Quadratic Programming">
  <figcaption><strong>Hình 24.4:</strong> Biểu diễn hình học của Quadratic Programming.</figcaption>
</figure>

### 24.5.2 Ví dụ về QP

**Bài toán vui:** Có một hòn đảo có dạng một đa giác lồi. Một con thuyền ở ngoài biển thì cần đi theo hướng nào để tới đảo nhanh nhất, giả sử rằng tốc độ của sóng và gió bằng 0. Có thể thấy rằng nghiệm của bài toán chính là một góc của đảo gần con thuyền nhất hoặc hình chiếu vuông góc của thuyền tới cạnh gần nhất của đảo. Đây chính là bài toán tìm khoảng cách từ một điểm tới một polyhedron.

Bài toán tìm khoảng cách từ một điểm tới một polyhedron: cho một polyhedron là tập hợp các điểm thoả mãn $\mathbf{Ax} \preceq \mathbf{b}$, và một điểm $\mathbf{u}$, tìm điểm $\mathbf{x}$ thuộc polyhedron đó sao cho khoảng cách Euclidean giữa $\mathbf{x}$ và $\mathbf{u}$ là nhỏ nhất. Đây là một bài toán QP có dạng

$$
\begin{aligned}
\mathbf{x} ={} &\arg\min_{\mathbf{x}} \frac{1}{2}\|\mathbf{x} - \mathbf{u}\|_2^2 \\
\text{thoả mãn: } &\mathbf{Gx} \preceq \mathbf{h}
\end{aligned}
$$

Hàm mục tiêu đạt giá trị nhỏ nhất bằng 0 nếu $\mathbf{u}$ nằm trong polyhedron đó và nghiệm chính là $\mathbf{x} = \mathbf{u}$. Khi $\mathbf{u}$ không nằm trong polyhedron, ta viết

$$\frac{1}{2}\|\mathbf{x} - \mathbf{u}\|_2^2 = \frac{1}{2}(\mathbf{x} - \mathbf{u})^T(\mathbf{x} - \mathbf{u}) = \frac{1}{2}\mathbf{x}^T\mathbf{x} - \mathbf{u}^T\mathbf{x} + \frac{1}{2}\mathbf{u}^T\mathbf{u}$$

Biểu thức này có dạng hàm mục tiêu như trong (24.17) với $\mathbf{P} = \mathbf{I}, \mathbf{q} = -\mathbf{u}, \mathbf{r} = \frac{1}{2}\mathbf{u}^T\mathbf{u}$, trong đó $\mathbf{I}$ là ma trận đơn vị.

### 24.5.3 Giải QP bằng CVXOPT

Xét bài toán được cho trên <FigRef figs="24.5">Hình 24.5</FigRef>. Ta cần tìm khoảng cách từ điểm có toạ độ $(10, 10)$ tới hình đa giác lồi màu xám. Chú ý rằng khoảng cách từ một điểm tới một tập hợp chính là khoảng cách từ điểm đó tới điểm gần nhất trong tập hợp. Bài toán này được viết dưới dạng QP như sau:

<figure id="fig-24-5">
  <img src="/figures/ch24/fig-24-5.jpg" alt="Hình 24.5 Ví dụ về khoảng cách giữa một điểm và một polyhedron">
  <figcaption><strong>Hình 24.5:</strong> Ví dụ về khoảng cách giữa một điểm và một polyhedron.</figcaption>
</figure>

$$
\begin{aligned}
(x, y) ={} &\arg\min_{x,y} (x - 10)^2 + (y - 10)^2 \\
\text{thoả mãn: } &\begin{bmatrix} 1 & 1 \\ 2 & 1 \\ 1 & 4 \\ -1 & 0 \\ 0 & -1 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} \preceq \begin{bmatrix} 10 \\ 16 \\ 32 \\ 0 \\ 0 \end{bmatrix}
\end{aligned}
$$

*Feasible set* trong bài toán được lấy từ Bài toán canh tác, và $\mathbf{u} = [10, 10]^T$. Bài toán này có thể được giải bằng CVXOPT như sau:

```python
from cvxopt import matrix, solvers
P = matrix([[1., 0.], [0., 1.]])
q = matrix([-10., -10.])
G = matrix([[1., 2., 1., -1., 0.], [1., 1., 4., 0., -1.]])
h = matrix([10., 16., 32., 0., 0])

solvers.options['show_progress'] = False
sol = solvers.qp(P, q, G, h)

print('Solution:')
print(sol['x'])
```

*Kết quả:*

```text
Solution:
[ 5.00e+00]
[ 5.00e+00]
```

Như vậy, nghiệm của bài toán tối ưu này là điểm có toạ độ $(5, 5)$.

## 24.6 Geometric Programming {#geometric-programming}

Trong mục này, chúng ta cùng thảo luận một lớp các bài toán *không lồi* khi quan sát hàm mục tiêu và các hàm ràng buộc, nhưng có thể được biến đổi về dạng *lồi* bằng một vài kỹ thuật không quá phức tạp. Trước hết, ta làm quen với hai khái niệm *monomial* và *posynomial*.

### 24.6.1 Monomial và posynomial

Một hàm số $f : \mathbb{R}^n \to \mathbb{R}$ với tập xác định $\mathbf{dom}\,f = \mathbb{R}_{++}^n$ (tất cả các phần tử đều là số dương) có dạng

$$f(\mathbf{x}) = c x_1^{a_1} x_2^{a_2} \dots x_n^{a_n} \tag{24.18}$$

trong đó $c > 0$ và $a_i \in \mathbb{R}$, được gọi là một *monomial function* (khái niệm này khá giống với *đơn thức* trong chương trình phổ thông, nhưng sách giáo khoa định nghĩa với $c$ bất kỳ và $a_i$ là các số tự nhiên).

Tổng của các monomial

$$f(\mathbf{x}) = \sum_{k=1}^K c_k x_1^{a_{1k}} x_2^{a_{2k}} \dots x_n^{a_{nk}} \tag{24.19}$$

trong đó các $c_k > 0$, được gọi là *posynomial function* (*đa thức*), hoặc đơn giản là *posynomial*.

### 24.6.2 Geometric programming

<CalloutBox type="definition" title="Geometric programming (GP)">

$$
\begin{aligned}
\mathbf{x} ={} &\arg\min_{\mathbf{x}} f_0(\mathbf{x}) \\
\text{thoả mãn: } &f_i(\mathbf{x}) \le 1, \quad i = 1, 2, \dots, m \\
&h_j(\mathbf{x}) = 1, \quad j = 1, 2, \dots, p
\end{aligned} \tag{24.20}
$$

*trong đó $f_0, f_1, \dots, f_m$ là các posynomials và $h_1, \dots, h_p$ là các monomials.*

</CalloutBox>

Điều kiện $\mathbf{x} \succ 0$ đã được ẩn đi.

Chú ý rằng nếu $f$ là một *posynomial*, $h$ là một *monomial* thì $f/h$ là một *posynomial*.

Ví dụ, bài toán tối ưu

$$
\begin{aligned}
(x, y, z) ={} &\arg\min_{x,y,z} x/y \\
\text{thoả mãn: } &1 \le x \le 2 \\
&x^3 + 2y/z \le \sqrt{y} \\
&x/y = z
\end{aligned} \tag{24.21}
$$

có thể được viết lại dưới dạng GP:

$$
\begin{aligned}
(x, y, z) ={} &\arg\min_{x,y,z} xy^{-1} \\
\text{thoả mãn: } &x^{-1} \le 1 \\
&(1/2)x \le 1 \\
&x^3 y^{-1/2} + 2y^{1/2} z^{-1} \le 1 \\
&xy^{-1} z^{-1} = 1
\end{aligned} \tag{24.22}
$$

Bài toán này rõ ràng là *không lồi* vì cả hàm mục tiêu và điều kiện ràng buộc đều không lồi.

### 24.6.3 Biến đổi GP về dạng bài toán tối ưu lồi

GP có thể được biến đổi về dạng lồi bằng cách sau đây. Đặt $y_i = \log(x_i)$, tức $x_i = \exp(y_i)$. Nếu $f$ là một *monomial function* của $\mathbf{x}$ thì:

$$f(\mathbf{x}) = c(\exp(y_1))^{a_1} \dots (\exp(y_n))^{a_n} = c\exp\left(\sum_{i=1}^n a_i y_i\right) = \exp(\mathbf{a}^T\mathbf{y} + b)$$

với $b = \log(c)$. Lúc này, hàm số $g(\mathbf{y}) = \exp(\mathbf{a}^T\mathbf{y} + b)$ là một hàm lồi theo $\mathbf{y}$. (Bạn đọc có thể chứng minh theo định nghĩa rằng hợp của hai hàm lồi là một hàm lồi. Trong trường hợp này, hàm $\exp$ và hàm *affine* trên đều là các hàm lồi.)

Tương tự như thế, *posynomial* trong đẳng thức (24.19) có thể được viết dưới dạng

$$f(\mathbf{x}) = \sum_{k=1}^K \exp(\mathbf{a}_k^T\mathbf{y} + b_k)$$

trong đó $\mathbf{a}_k = [a_{1k}, \dots, a_{nk}]^T$, $b_k = \log(c_k)$ và $y_i = \log(x_i)$. Lúc này, *posynomial* đã được viết dưới dạng tổng của các hàm $\exp$ của các hàm *affine*, và vì vậy là một hàm lồi theo $\mathbf{y}$, nhắc lại rằng tổng của các hàm lồi là một hàm lồi.

Bài toán GP (24.20) được viết lại dưới dạng:

$$
\begin{aligned}
\mathbf{y} ={} &\arg\min_{\mathbf{y}} \sum_{k=1}^{K_0} \exp(\mathbf{a}_{0k}^T\mathbf{y} + b_{0k}) \\
\text{thoả mãn: } &\sum_{k=1}^{K_i} \exp(\mathbf{a}_{ik}^T\mathbf{y} + b_{ik}) \le 1, \quad i = 1, \dots, m \\
&\exp(\mathbf{g}_j^T\mathbf{y} + h_j) = 1, \quad j = 1, \dots, p
\end{aligned} \tag{24.23}
$$

với $\mathbf{a}_{ik} \in \mathbb{R}^n, \forall i = 0, \dots, m$ và $\mathbf{g}_j \in \mathbb{R}^n, \forall j = 1, \dots, p$.

Với chú ý rằng hàm số $\log\left(\sum_{i=1}^m \exp(g_i(\mathbf{z}))\right)$ là một hàm lồi theo $\mathbf{z}$ nếu $g_i$ là các hàm *lồi* (xin bỏ qua phần chứng minh), ta có thể viết lại bài toán (24.23) dưới dạng *lồi* bằng cách lấy $\log$ của các hàm như sau.

**Geometric programming dưới dạng bài toán tối ưu lồi**

$$
\begin{aligned}
\text{minimize}_{\mathbf{y}} \quad &\tilde{f}_0(\mathbf{y}) = \log\left(\sum_{k=1}^{K_0} \exp(\mathbf{a}_{0k}^T\mathbf{y} + b_{0k})\right) \\
\text{thoả mãn: } &\tilde{f}_i(\mathbf{y}) = \log\left(\sum_{k=1}^{K_i} \exp(\mathbf{a}_{ik}^T\mathbf{y} + b_{ik})\right) \le 0, \quad i = 1, \dots, m \\
&\tilde{h}_j(\mathbf{y}) = \mathbf{g}_j^T\mathbf{y} + h_j = 0, \quad j = 1, \dots, p
\end{aligned} \tag{24.24}
$$

Lúc này, ta có thể nói rằng GP tương đương với một bài toán tối ưu lồi vì hàm mục tiêu và các hàm bất đẳng thức ràng buộc trong (24.24) đều là hàm lồi, đồng thời điều kiện đẳng thức cuối cùng chính là dạng *affine*. Dạng này thường được gọi là *geometric program in convex form* (để phân biệt nó với dạng định nghĩa của GP).

### 24.6.4 Giải GP bằng CVXOPT

Quay lại ví dụ về Bài toán đóng thùng *không có ràng buộc* và hàm mục tiêu là $f(x, y, z) = 40x^{-1}y^{-1}z^{-1} + 2xy + 2yz + 2zx$ là một posynomial. Vậy đây là một GP.

Nghiệm của bài toán có thể được tìm bằng CVXOPT như sau:

```python
from cvxopt import matrix, solvers
from math import log, exp# gp
from numpy import array
import numpy as np

K = [4] # number of monomials
F = matrix([[-1., 1., 1., 0.],
            [-1., 1., 0., 1.],
            [-1., 0., 1., 1.]])
g = matrix([log(40.), log(2.), log(2.), log(2.)])
solvers.options['show_progress'] = False
sol = solvers.gp(K, F, g)

print('Solution:')
print(np.exp(np.array(sol['x'])))

print('\nchecking sol^5')
print(np.exp(np.array(sol['x']))**5)
```

*Kết quả:*

```text
Solution:
[[ 1.58489319]
 [ 1.58489319]
 [ 1.58489319]]

checking sol^5
[[ 9.9999998]
 [ 9.9999998]
 [ 9.9999998]]
```

Nghiệm thu được chính là $x = y = z = \sqrt[5]{10}$. Bạn đọc được khuyến khích đọc thêm chỉ dẫn của hàm `solvers.gp` (<https://goo.gl/5FEBtn>) để hiểu cách thiết lập và giải bài toán GP.

## 24.7 Tóm tắt {#tom-tat}

- Các bài toán tối ưu xuất hiện rất nhiều trong thực tế, trong đó tối ưu lồi đóng một vai trò quan trọng. Trong bài toán tối ưu lồi, nếu tìm được cực trị thì cực trị đó chính là một điểm *optimal* của bài toán (nghiệm của bài toán).
- Có nhiều bài toán tối ưu không được viết dưới dạng lồi nhưng có thể biến đổi về dạng lồi, ví dụ như bài toán geometric programming.
- Linear programming và quadratic programming đóng một vai trò quan trọng trong toán tối ưu, được sử dụng nhiều trong các thuật toán Machine Learning.
- Thư viện CVXOPT được dùng để tối ưu nhiều bài toán tối ưu lồi, rất dễ sử dụng và thời gian chạy tương đối nhanh. Phù hợp với mục đích học tập và nghiên cứu.

[^1]: Nghiệm cho bài toán này có thể nhận thấy ngay là $x = 600, y = 0, z = 0, t = 400$. Nếu số lượng ràng buộc và số biến nhiều hơn, chúng ta cần một lời giải có thể tìm được bằng cách lập trình.
