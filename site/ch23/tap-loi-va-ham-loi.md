---
title: "Chương 23: Tập lồi và hàm lồi"
description: "Chương 23: Tập lồi và hàm lồi — định nghĩa tập lồi và hàm lồi, norm balls, convex hull, level sets, sublevel sets, điều kiện lồi bậc nhất và bậc hai."
---

# Chương 23: Tập lồi và hàm lồi

## 23.1 Giới thiệu {#gioi-thieu}

Các bài toán tối ưu đã thảo luận trong cuốn sách này đều là các *bài toán tối ưu không ràng buộc* (*unconstrained optimization problems*), tức tối ưu hàm mất mát mà không có *điều kiện ràng buộc* (*constraints*) nào về nghiệm. Tuy nhiên, không chỉ trong Machine Learning, trên thực tế các bài toán tối ưu thường có rất nhiều ràng buộc khác nhau.

Trong toán tối ưu, một bài toán có ràng buộc thường được viết dưới dạng

$$
\begin{aligned}
\mathbf{x}^* &= \arg\min_{\mathbf{x}} f_0(\mathbf{x}) \\
\text{subject to:} \quad f_i(\mathbf{x}) &\le 0, \quad i = 1, 2, \dots, m \\
h_j(\mathbf{x}) &= 0, \quad j = 1, 2, \dots, p
\end{aligned}
$$

Trong đó, vector $\mathbf{x} = [x_1, x_2, \dots, x_n]^T$ được gọi là *biến tối ưu* (*optimization variable*). Hàm số $f_0 : \mathbb{R}^n \to \mathbb{R}$ được gọi là *hàm mục tiêu* (*objective function*, các hàm mục tiêu trong Machine Learning thường được gọi là hàm mất mát). Các hàm số $f_i, h_j : \mathbb{R}^n \to \mathbb{R}, i = 1, 2, \dots, m; j = 1, 2, \dots, p$ được gọi là các *hàm ràng buộc* (hoặc đơn giản là ràng buộc - *constraints*). Tập hợp các điểm $\mathbf{x}$ thỏa mãn các *ràng buộc* được gọi là *feasible set*. Mỗi điểm trong *feasible set* được gọi là một *feasible point*, các điểm không trong *feasible set* được gọi là các *infeasible point*.

**Chú ý:**

- Nếu bài toán là tìm giá trị lớn nhất thay vì nhỏ nhất của hàm mục tiêu, ta chỉ cần đổi dấu của $f_0(\mathbf{x})$.
- Nếu ràng buộc là lớn hơn hoặc bằng, tức $f_i(\mathbf{x}) \ge b_i$, ta chỉ cần đổi dấu của ràng buộc là sẽ có điều kiện nhỏ hơn hoặc bằng $-f_i(\mathbf{x}) \le -b_i$.
- Các ràng buộc cũng có thể là *lớn hơn* hoặc *nhỏ hơn*.
- Nếu ràng buộc là *bằng nhau*, tức $h_j(\mathbf{x}) = 0$, ta có thể viết nó dưới dạng hai bất đẳng thức $h_j(\mathbf{x}) \le 0$ và $-h_j(\mathbf{x}) \le 0$. Trong một vài tài liệu, người ta bỏ các phương trình ràng buộc $h_j(\mathbf{x}) = 0$ đi.
- Trong chương này, $\mathbf{x}, \mathbf{y}$ được dùng chủ yếu để ký hiệu các biến số, không phải là dữ liệu như trong các chương trước. Biến tối ưu chính là biến được ghi dưới dấu arg min. Khi viết một bài toán tối ưu, ta cần chỉ rõ biến nào cần được tối ưu, biến nào là cố định.

Các bài toán tối ưu, nhìn chung không có cách giải tổng quát, thậm chí có rất nhiều bài chưa có lời giải hiệu quả. Hầu hết các phương pháp tìm nghiệm không chứng minh được nghiệm tìm được có phải thực sự là điểm làm cho hàm số đạt giá trị nhỏ nhất hay lớn nhất hay không (*global optimal*). Thay vào đó, nghiệm thường là các *điểm cực trị* (*local optimal*). Trong nhiều trường hợp, các nghiệm *local optimal* cũng mang lại những kết quả tốt.

Để bắt đầu nghiên cứu về tối ưu, chúng ta cần biết tới một mảng rất quan trọng trong đó, có tên là *tối ưu lồi* (*convex optimization*), trong đó *hàm mục tiêu* là một *hàm lồi* (*convex function*), *feasible set* là một *tập lồi* (*convex set*). Những tính chất đặc biệt về *local optimal* và *global optimal* của một *hàm lồi* khiến *tối ưu lồi* trở nên cực kỳ quan trọng. Trong chương này, chúng ta sẽ thảo luận định nghĩa và các tính chất cơ bản của tập lồi và hàm lồi. *Bài toán tối ưu lồi* (*convex optimization problems*) sẽ được đề cập trong chương tiếp theo.

## 23.2 Tập lồi – Convex sets {#tap-loi}

### 23.2.1 Định nghĩa

Bạn đọc có thể đã biết đến khái niệm *đa giác lồi*. Lồi, hiểu đơn giản, là *phình ra ngoài*, hoặc nhô ra ngoài. Trong toán học, *bằng phẳng* cũng được coi là lồi.

**Định nghĩa không chính thức của tập lồi:** Một tập hợp được gọi là tập lồi nếu mọi điểm trên đoạn thẳng nối hai điểm bất kỳ trong tập hợp đó đều thuộc tập hợp đó.

Một vài ví dụ về tập lồi được cho trong <FigRef figs="23.1">Hình 23.1</FigRef>. Các hình với đường biên màu đen thể hiện việc biên cũng thuộc vào hình đó, biên màu trắng thể hiện việc biên đó không nằm trong hình. Đường thẳng hoặc đoạn thẳng cũng là một tập lồi theo định nghĩa phía trên.

<figure id="fig-23-1">
  <img src="/figures/ch23/fig-23-1.jpg" alt="Hình 23.1 Các ví dụ về tập lồi">
  <figcaption><strong>Hình 23.1:</strong> Các ví dụ về tập lồi.</figcaption>
</figure>

#### Một vài ví dụ thực tế:

- Giả sử có một căn phòng có dạng hình lồi, nếu ta đặt một bóng đèn đủ sáng ở bất kỳ vị trí nào trên trần nhà, mọi điểm trong căn phòng đều được chiếu sáng.
- Nếu một đất nước có bản đồ dạng một hình lồi thì đoạn thẳng nối hai thành phố bất kỳ trong đất nước đó nằm trọn vẹn trong nước đó. Một cách lý tưởng, mọi đường bay trong đất nước đều được tối ưu vì chi phí bay thẳng ít hơn chi phí bay đường vòng hoặc qua không phận của nước khác. Bản đồ Việt Nam không có dạng lồi vì đường thẳng nối sân bay Nội Bài và Tân Sơn Nhất đi qua địa phận Campuchia.

<FigRef figs="23.2">Hình 23.2</FigRef> minh hoạ một vài ví dụ về các tập không phải là tập lồi, nói gọn là *tập không lồi* (*nonconvex set*). Ba hình đầu tiên không phải là lồi vì các *đường nét đứt* chứa nhiều điểm không nằm trong các tập đó. Hình thứ tư, hình vuông không có biên ở đáy, không phải là một *tập lồi* vì *đoạn thẳng* nối hai điểm ở đáy có thể chứa phần ở giữa không thuộc tập đang xét (nếu không có biên thì hình vuông vẫn là một *tập lồi*, nhưng *biên nửa vời* như ví dụ này thì *hãy chú ý*). Một *đường cong* bất kỳ cũng không phải là *tập lồi* vì dễ thấy *đường thẳng* nối hai điểm bất kỳ không thuộc *đường cong* đó.

<figure id="fig-23-2">
  <img src="/figures/ch23/fig-23-2.jpg" alt="Hình 23.2 Các ví dụ về tập không lồi">
  <figcaption><strong>Hình 23.2:</strong> Các ví dụ về tập không lồi.</figcaption>
</figure>

Để mô tả một *tập lồi* dưới dạng toán học, ta sử dụng

<CalloutBox type="definition" title="Định nghĩa 23.1: Convex set–Tập hợp lồi">

Một tập hợp $\mathcal{C}$ được gọi là một *tập lồi* nếu với hai điểm bất kỳ $\mathbf{x}_1, \mathbf{x}_2 \in \mathcal{C}$, điểm $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ cũng nằm trong $\mathcal{C}$ với bất kỳ $0 \le \theta \le 1$.

</CalloutBox>

Có thể thấy rằng, tập hợp các điểm có dạng $(\theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2)$ chính là *đoạn thẳng* nối hai điểm $\mathbf{x}_1$ và $\mathbf{x}_2$.

Với định nghĩa này thì *toàn bộ không gian* là một *tập lồi* vì đoạn thẳng nào cũng nằm trong không gian đó. *Tập rỗng* cũng có thể coi là một *trường hợp đặc biệt* của *tập lồi*.

### 23.2.2 Các ví dụ về tập lồi

#### Siêu mặt phẳng và nửa không gian

<CalloutBox type="definition" title="Định nghĩa 23.2: Hyperplane–Siêu mặt phẳng">

Một *siêu mặt phẳng*, hay *siêu phẳng* (hyperplane) trong không gian $n$ chiều là tập hợp các điểm thỏa mãn phương trình

$$a_1x_1 + a_2x_2 + \cdots + a_nx_n = \mathbf{a}^T\mathbf{x} = b \tag{23.1}$$

với $b, a_i, i = 1, 2, \dots, n$ là các số thực.

</CalloutBox>

Hyperplanes là các *tập lồi*. Điều này có thể được suy ra từ Định nghĩa 23.1. Thật vậy, nếu

$$\mathbf{a}^T\mathbf{x}_1 = \mathbf{a}^T\mathbf{x}_2 = b$$

thì với $0 \le \theta \le 1$ bất kỳ, ta có $\mathbf{a}^T\mathbf{x}_\theta = \mathbf{a}^T(\theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2) = \theta b + (1 - \theta)b = b$

<CalloutBox type="definition" title="Định nghĩa 23.3: Halfspace–Nửa không gian">

Một *nửa không gian* (halfspace) trong không gian $n$ chiều là tập hợp các điểm thỏa mãn bất phương trình

$$a_1x_1 + a_2x_2 + \cdots + a_nx_n = \mathbf{a}^T\mathbf{x} \le b$$

với $b, a_i, i = 1, 2, \dots, n$ là các số thực.

</CalloutBox>

Các halfspace cũng là các *tập lồi*, bạn đọc có thể dễ dàng nhận thấy theo Định nghĩa 23.1 và cách chứng minh tương tự như trên.

#### Norm balls

<CalloutBox type="definition" title="Định nghĩa 23.4: Norm ball">

Cho một tâm $\mathbf{x}_c$ và một bán kính $r$ và khoảng cách giữa các điểm được xác định bởi một norm. *Norm ball* tương ứng là tập hợp các điểm thoả mãn

$$B(\mathbf{x}_c, r) = \{\mathbf{x} | \lVert\mathbf{x} - \mathbf{x}_c\rVert_2 \le r\} = \{\mathbf{x}_c + r\mathbf{u} | \lVert\mathbf{u}\rVert_2 \le 1\}$$

</CalloutBox>

Khi norm là $\ell_2$ norm, ta có norm ball là một hình tròn trong không gian hai chiều, hình cầu trong không gian ba chiều, hoặc siêu cầu trong các không gian nhiều chiều. Khi dùng $\ell_2$ norm, norm ball được gọi là *Euclidean ball*.

Norm balls là các *tập lồi*. Để chứng minh việc này, ta dùng Định nghĩa 23.1 và bất đẳng thức tam giác của norms. Với $\mathbf{x}_1, \mathbf{x}_2$ bất kỳ thuộc $B(\mathbf{x}_c, r)$ và $0 \le \theta \le 1$ bất kỳ, xét $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$, ta có

$$
\begin{aligned}
\lVert\mathbf{x}_\theta - \mathbf{x}_c\rVert &= \lVert\theta(\mathbf{x}_1 - \mathbf{x}_c) + (1 - \theta)(\mathbf{x}_2 - \mathbf{x}_c)\rVert \\
&\le \theta\lVert\mathbf{x}_1 - \mathbf{x}_c\rVert + (1 - \theta)\lVert\mathbf{x}_2 - \mathbf{x}_c\rVert \le \theta r + (1 - \theta)r = r
\end{aligned}
$$

Vậy $\mathbf{x}_\theta \in B(\mathbf{x}_c, r)$.

<FigRef figs="23.3">Hình 23.3</FigRef> minh họa tập hợp các điểm có tọa độ $(x, y)$ trong không gian hai chiều thỏa mãn:

$$(|x|^p + |y|^p)^{1/p} \le 1 \tag{23.2}$$

với hàng trên là các tập với $0 < p < 1$, là các pseudo-norm, và hàng dưới tương ứng với $p \ge 1$, là các norm thực sự. Chúng ta có thể thấy rằng khi $p$ nhỏ gần bằng 0, tập hợp các điểm thỏa mãn bất đẳng thức (23.2) gần như nằm trên các trục tọa độ và bị chặn trong đoạn $[0, 1]$. Quan sát này sẽ giúp ích cho các bạn khi làm việc với pseudo-norm 0. Khi $p \to \infty$, các tập hợp hội tụ về hình vuông. Đây cũng là một trong các lý do vì sao cần có điều kiện $p \ge 1$ khi định nghĩa $\ell_p$ norm.

<figure id="fig-23-3">
  <img src="/figures/ch23/fig-23-3.jpg" alt="Hình 23.3 Hình dạng các tập hợp bị chặn bởi pseudo-norm và norm">
  <figcaption><strong>Hình 23.3:</strong> Hình dạng của các tập hợp bị chặn bởi (a) các pseudo-norm và (b) các norm.</figcaption>
</figure>

### 23.2.3 Giao của các tập lồi

Giao của các tập lồi là một *tập lồi*. Việc này có thể nhận ra trong <FigRef figs="23.4">Hình 23.4a</FigRef>. Giao của hai trong ba hoặc cả ba tập lồi đều là các tập lồi. Việc này có thể được chứng minh theo Định nghĩa 23.1. Nếu $\mathbf{x}_1, \mathbf{x}_2$ thuộc vào giao của các tập lồi, tức thuộc tất cả các *tập lồi* đã cho, thì $(\theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2)$ cũng thuộc vào tất cả các tập lồi, tức thuộc vào giao của chúng.

<figure id="fig-23-4">
  <img src="/figures/ch23/fig-23-4.jpg" alt="Hình 23.4 Giao của các tập lồi và polyhedron">
  <figcaption><strong>Hình 23.4:</strong> (a) Giao của các tập lồi là một tập lồi. (b) Giao của các hyperplanes và halfspace là một tập lồi và được gọi là polyhedron (số nhiều là polyhedra).</figcaption>
</figure>

Từ đó suy ra giao của các *halfspaces* và các *hyperplanes* cũng là một *tập lồi*. Chúng là các đa giác lồi trong không gian hai chiều và đa diện lồi trong không gian ba chiều. Trong không gian nhiều chiều, giao của các *halfspaces* và *hyperplanes* được gọi là **polyhedra**. Giả sử có $m$ *halfspace* và $p$ *hyperplanes*. Mỗi một *halfspace* có thể được viết dưới dạng $\mathbf{a}_i^T\mathbf{x} \le b_i, \forall i = 1, 2, \dots, m$. Mỗi một *hyperplane* có thể được viết dưới dạng $\mathbf{c}_i^T\mathbf{x} = d_i, \forall i = 1, 2, \dots, p$.

Vậy nếu đặt $\mathbf{A} = [\mathbf{a}_1, \mathbf{a}_2, \dots, \mathbf{a}_m]$, $\mathbf{b} = [b_1, b_2, \dots, b_m]^T$, $\mathbf{C} = [\mathbf{c}_1, \mathbf{c}_2, \dots, \mathbf{c}_p]$ và $\mathbf{d} = [d_1, d_2, \dots, d_p]^T$, ta có thể viết polyhedron dưới dạng tập hợp các điểm $\mathbf{x}$ thỏa mãn

$$\mathbf{A}^T\mathbf{x} \preceq \mathbf{b}, \quad \mathbf{C}^T\mathbf{x} = \mathbf{d}$$

trong đó $\preceq$ là *element-wise*, tức mỗi phần tử trong vế trái nhỏ hơn hoặc bằng phần tử tương ứng trong vế phải.

### 23.2.4 Tổ hợp lồi và bao lồi

<CalloutBox type="definition" title="Định nghĩa 23.5: Tổ hợp lồi–Convex combination">

Một điểm được gọi là *tổ hợp lồi* (*convex combination*) của các điểm $\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_k$ nếu nó có thể được viết dưới dạng

$$\mathbf{x} = \theta_1\mathbf{x}_1 + \theta_2\mathbf{x}_2 + \cdots + \theta_k\mathbf{x}_k,$$

với $\theta_1 + \theta_2 + \cdots + \theta_k = 1$ và $\theta_i \ge 0, \forall i = 1, 2, \dots, k$

</CalloutBox>

*Bao lồi* (*convex hull*) của một tập hợp **bất kỳ** là tập hợp tất cả các điểm là *convex combination* của tập hợp đó. *Convex hull* của một tập bất kỳ là một *convex set*. *Convex hull* của một *convex set* là chính nó. *Convex hull* của một tập hợp chính là *convex set* **nhỏ nhất** chứa tập hợp đó. Khái niệm **nhỏ nhất** được hiểu là mọi *tập lồi* chứa **toàn bộ** một tập hợp bất kỳ đều chứa *convex hull* của tập hợp đó.

Nhắc lại về khái niệm *linear separable* đã sử dụng nhiều trong cuốn sách. Hai tập hợp được gọi là *linearly separable* nếu các *convex hull* của chúng không có điểm chung.

Trong <FigRef figs="23.5">Hình 23.5</FigRef>, *convex hull* của các điểm màu xanh là vùng màu xám bao bởi đa giác lồi. Ở <FigRef figs="23.5">Hình 23.5</FigRef> bên phải, *convex hull* của đa giác màu xanh là hợp của nó và phần tam giác màu xám.

<figure id="fig-23-5">
  <img src="/figures/ch23/fig-23-5.jpg" alt="Hình 23.5 Convex hull và separating hyperplane">
  <figcaption><strong>Hình 23.5:</strong> Trái: <em>convex hull</em> của các điểm màu xanh là đa giác lồi nhỏ nhất chứa toàn bộ các điểm này. Phải: <em>convex hull</em> của đa giác lõm nền xanh là hợp của nó và tam giác màu xám phía trên. Hai <em>convex hull</em> không giao nhau này có thể được phân tách hoàn toàn bằng một <em>hyperplane</em> (trong trường hợp này là một đường thẳng).</figcaption>
</figure>

<CalloutBox type="theorem" title="Định lý 23.1: Siêu phẳng phân chia–Separating hyperplane theorem">

Hai *tập lồi* *không rỗng* $\mathcal{C}, \mathcal{D}$ là *không giao nhau* nếu và chỉ nếu tồn tại một vector $\mathbf{a}$ và một số $b$ sao cho

$$\mathbf{a}^T\mathbf{x} \le b, \forall\mathbf{x} \in \mathcal{C}, \quad \mathbf{a}^T\mathbf{x} \ge b, \forall\mathbf{x} \in \mathcal{D}$$

</CalloutBox>

Tập hợp tất cả các điểm $\mathbf{x}$ thỏa mãn $\mathbf{a}^T\mathbf{x} = b$ chính là một hyperplane. Hyperplane này được gọi là *separating hyperplane*.

Ngoài ra, còn nhiều tính chất thú vị của các tập lồi và các phép toán bảo toàn tính chất lồi của một tập hợp, bạn đọc được khuyến khích đọc thêm Chương 2 của cuốn Convex Optimization [BV04].

## 23.3 Convex functions {#convex-functions}

### 23.3.1 Định nghĩa

Trước hết ta xem xét các hàm một biến với đồ thị của nó là một đường trong một mặt phẳng. Một hàm số được gọi là *lồi* nếu **tập xác định của nó là một tập lồi** và nếu ta nối hai điểm bất kỳ trên đồ thị hàm số đó, ta được một đoạn thẳng nằm về phía trên hoặc nằm trên đồ thị (xem <FigRef figs="23.6">Hình 23.6</FigRef>). Tập xác định (*domain*) của một hàm số $f(.)$ thường được ký hiệu là $\mathbf{dom}\,f$.

<figure id="fig-23-6">
  <img src="/figures/ch23/fig-23-6.jpg" alt="Hình 23.6 Định nghĩa hàm lồi">
  <figcaption><strong>Hình 23.6:</strong> Định nghĩa hàm lồi. Diễn đạt bằng lời, một hàm số là lồi nếu đoạn thẳng nối 2 điểm bất kỳ trên đồ thị của nó không nằm dưới đồ thị đó.</figcaption>
</figure>

<CalloutBox type="definition" title="Định nghĩa 23.6: Convex function–Hàm lồi">

Một hàm số $f : \mathbb{R}^n \to \mathbb{R}$ được gọi là một *hàm lồi* nếu $\mathbf{dom}\,f$ là một *tập lồi*, và:

$$f(\theta\mathbf{x} + (1 - \theta)\mathbf{y}) \le \theta f(\mathbf{x}) + (1 - \theta)f(\mathbf{y})$$

với mọi $\mathbf{x}, \mathbf{y} \in \mathbf{dom}\,f, 0 \le \theta \le 1$.

</CalloutBox>

Điều kiện $\mathbf{dom}\,f$ là một *tập lồi* là rất quan trọng. Nếu không có điều kiện này, tồn tại những $\theta$ mà $\theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ không thuộc $\mathbf{dom}\,f$, và sẽ không định nghĩa được $f(\theta\mathbf{x} + (1 - \theta)\mathbf{y})$.

Một hàm số $f$ được gọi là **concave** (tạm dịch là *lõm*) nếu $-f$ là *convex*. Một hàm số có thể không thuộc hai loại trên. Các hàm tuyến tính vừa *convex*, vừa *concave*.

<CalloutBox type="definition" title="Định nghĩa 23.7: Strictly convex function–Hàm lồi chặt">

Một hàm số $f : \mathbb{R}^n \to \mathbb{R}$ được gọi là *lồi chặt* (*strictly convex*) nếu $\mathbf{dom}\,f$ là một *tập lồi*, và

$$f(\theta\mathbf{x} + (1 - \theta)\mathbf{y}) < \theta f(\mathbf{x}) + (1 - \theta)f(\mathbf{y})$$

với mọi $\mathbf{x}, \mathbf{y} \in \mathbf{dom}\,f, \mathbf{x} \ne \mathbf{y}, 0 < \theta < 1$ (chỉ khác với hàm convex ở dấu nhỏ hơn).

</CalloutBox>

Tương tự với định nghĩa **strictly concave**.

**Nếu một hàm số là *strictly convex* và có điểm cực trị, thì điểm cực trị đó là duy nhất và cũng là *global minimum*.**

### 23.3.2 Các tính chất cơ bản

- Nếu $f(\mathbf{x})$ là *convex* thì $af(\mathbf{x})$ là *convex* nếu $a > 0$ và là *concave* nếu $a < 0$. Điều này có thể suy ra trực tiếp từ định nghĩa.
- Tổng của hai *hàm lồi* là một *hàm lồi*, với tập xác định là giao của hai tập xác định của hai hàm đã cho (nhắc lại rằng giao của hai *tập lồi* là một *tập lồi*)
- **Pointwise maximum** và **supremum**: Nếu các hàm số $f_1, f_2, \dots, f_m$ là *convex* thì:

$$f(\mathbf{x}) = \max\{f_1(\mathbf{x}), f_2(\mathbf{x}), \dots, f_m(\mathbf{x})\}$$

cũng là *convex* trên tập xác định là giao của tất cả các tập xác định của các hàm số trên. Hàm max phía trên cũng có thể thay thế bằng hàm *supremum*[^1]. Tính chất này có thể được chứng minh theo Định nghĩa 23.6. <FigRef figs="23.7">Hình 23.7</FigRef> minh hoạ tính chất này. Các hàm $f_1(\mathbf{x}), f_2(\mathbf{x})$ là các hàm lồi. Đường màu xanh chính là đồ thị của hàm số $f(\mathbf{x}) = \max(f_1(\mathbf{x}), f_2(\mathbf{x}))$. Mọi *đoạn thẳng* nối hai điểm bất kì trên đường màu xanh đều *không nằm dưới* nó.

<figure id="fig-23-7">
  <img src="/figures/ch23/fig-23-7.jpg" alt="Hình 23.7 Ví dụ về pointwise maximum">
  <figcaption><strong>Hình 23.7:</strong> Ví dụ về Pointwise maximum. Maximum của các hàm lồi là một hàm lồi.</figcaption>
</figure>

### 23.3.3 Ví dụ

#### Các hàm một biến

#### Ví dụ về các *convex functions* một biến:

- Hàm $y = ax + b$ là một *hàm lồi* vì *đoạn thẳng* nối hai điểm bất kỳ trên đường thẳng đó đều *không nằm phía dưới* đường thẳng đó.
- Hàm $y = e^{ax}$ với $a \in \mathbb{R}$ bất kỳ.
- Hàm $y = x^a$ trên tập các số thực dương và $a \ge 1$ hoặc $a \le 0$.
- Hàm *negative entropy* $y = x\log x$ trên tập các số thực dương.

<FigRef figs="23.8">Hình 23.8</FigRef> minh hoạ đồ thị của một số hàm convex thường gặp với biến một chiều.

<figure id="fig-23-8">
  <img src="/figures/ch23/fig-23-8.jpg" alt="Hình 23.8 Ví dụ các hàm convex một biến">
  <figcaption><strong>Hình 23.8:</strong> Ví dụ về các hàm <em>convex</em> một biến.</figcaption>
</figure>

#### Ví dụ về các *concave functions* một biến:

- Hàm $y = ax + b$ là một *concave function* vì $-y$ là một *convex function*.
- Hàm $y = x^a$ trên tập số dương và $0 \le a \le 1$.
- Hàm logarithm $y = \log(x)$ trên tập các số dương.

<FigRef figs="23.9">Hình 23.9</FigRef> minh hoạ đồ thị của một vài hàm số concave.

<figure id="fig-23-9">
  <img src="/figures/ch23/fig-23-9.jpg" alt="Hình 23.9 Ví dụ các hàm concave một biến">
  <figcaption><strong>Hình 23.9:</strong> Ví dụ về các hàm <em>concave</em> một biến.</figcaption>
</figure>

#### Affine functions

Các hàm số dạng $f(\mathbf{x}) = \mathbf{a}^T\mathbf{x} + b$ vừa là *convex*, vừa là *concave*.

Khi biến là một ma trận $\mathbf{X}$, các hàm affine được định nghĩa có dạng:

$$f(\mathbf{X}) = \text{trace}(\mathbf{A}^T\mathbf{X}) + b$$

trong đó, $\mathbf{A}$ là một ma trận có cùng kích thước như $\mathbf{X}$ để đảm bảo phép nhân ma trận thực hiện được và kết quả là một ma trận vuông.

#### Dạng toàn phương – Quadratic form

Hàm bậc hai một biến có dạng $f(x) = ax^2 + bx + c$ là *convex* nếu $a > 0$, là *concave* nếu $a < 0$.

Với biến là một vector $\mathbf{x} = [x_1, x_2, \dots, x_n]$, một *dạng toàn phương* (*quadratic form*) là một hàm số có dạng

$$f(\mathbf{x}) = \mathbf{x}^T\mathbf{Ax} + \mathbf{b}^T\mathbf{x} + c$$

với $\mathbf{A}, \mathbf{b}$ là các ma trận và vector với chiều phù hợp và $\mathbf{A}$ thường là một ma trận đối xứng.

Nếu $\mathbf{A}$ là một ma trận (nửa) xác định dương thì $f(\mathbf{x})$ là một hàm convex. Nếu $\mathbf{A}$ là một ma trận (nửa) xác định âm, $f(\mathbf{x})$ là một *concave function*.

Nhắc lại hàm mất mát trong *linear regression* có dạng

$$
\begin{aligned}
\mathcal{L}(\mathbf{w}) &= \frac{1}{2N}\lVert\mathbf{y} - \mathbf{X}^T\mathbf{w}\rVert_2^2 = \frac{1}{2N}(\mathbf{y} - \mathbf{X}^T\mathbf{w})^T(\mathbf{y} - \mathbf{X}^T\mathbf{w}) \\
&= \frac{1}{2N}\mathbf{w}^T\mathbf{XX}^T\mathbf{w} - \frac{1}{N}\mathbf{y}^T\mathbf{X}^T\mathbf{w} + \frac{1}{2N}\mathbf{y}^T\mathbf{y}
\end{aligned}
$$

vì $\mathbf{XX}^T$ là một ma trận nửa xác định dương, hàm mất mát của *linear regression* chính là một *convex function*.

#### Norms

Mọi hàm số bất kỳ thỏa mãn ba điều kiện của norm đều là convex. Việc này có thể được trực tiếp suy ra từ bất đẳng thức tam giác của một norm.

<FigRef figs="23.10">Hình 23.10</FigRef> minh hoạ hai ví dụ về bề mặt của $\ell_1$ norm và $\ell_2$ norm trong không gian hai chiều (chiều thứ ba là giá trị của hàm số). Nhận thấy rằng các bề mặt này đều có một *đáy duy nhất* tương ứng với *gốc tọa độ* (đây chính là điều kiện đầu tiên của norm). Điều này cho thấy nếu ta *thả một hòn bi* ở vị trí bất kỳ trên các bề mặt này, cuối cùng nó sẽ *lăn về đáy*. Nếu liên tưởng tới thuật toán *gradient descent* thì việc áp dụng thuật toán này vào các bài toán không ràng buộc với hàm mục tiêu là *strictly convex* (và giả sử là khả vi, tức có đạo hàm) sẽ cho kết quả rất tốt với *learning rate* phù hợp. Tính chất này khiến cho các hàm convex và strictly convex được đặc biệt quan tâm trong tối ưu.

<figure id="fig-23-10">
  <img src="/figures/ch23/fig-23-10.jpg" alt="Hình 23.10 Mặt của các norm hai biến">
  <figcaption><strong>Hình 23.10:</strong> Ví dụ về mặt của các norm hai biến.</figcaption>
</figure>

Hai hàm tiếp theo là ví dụ về các hàm không phải convex hay concave. Hàm thứ nhất $f(x, y) = x^2 - y^2$ là một hyperbolic, hàm thứ hai $f(x, y) = \frac{1}{10}(x^2 + 2y^2 - 2\sin(xy))$. Các bề mặt của hai hàm này được minh hoạ trên <FigRef figs="23.11">Hình 23.11</FigRef>

<figure id="fig-23-11">
  <img src="/figures/ch23/fig-23-11.jpg" alt="Hình 23.11 Các hàm hai biến không convex">
  <figcaption><strong>Hình 23.11:</strong> Ví dụ về các hàm hai biến không <em>convex</em>.</figcaption>
</figure>

### 23.3.4 Contours–level sets

Để khảo sát tính lồi của các bề mặt trong không gian ba chiều, việc minh hoạ trực tiếp như các ví dụ trên đây có thể khó tưởng tượng hơn. Một phương pháp thường được sử dụng là dùng các *đường đồng mức* (*contour* hay *level set*). Contours là cách mô tả các mặt trong không gian ba chiều trong không gian hai chiều. Ở đó, các điểm thuộc cùng một *đường* tương ứng với các điểm làm cho hàm số có giá trị như nhau. Mỗi *đường* đó còn được gọi là một *level set*. Trong <FigRef figs="23.10">Hình 23.10</FigRef> và <FigRef figs="23.11">Hình 23.11</FigRef>, các contour của các mặt trên mặt phẳng $\mathrm{O}xy$ chính là các *level set*. Nói cách khác, mỗi *đường* *level set* là một *vết cắt* nếu ta cắt các bề mặt bởi một mặt phẳng song song với mặt phẳng $\mathrm{O}xy$.

Khi khảo sát tính lồi của một hàm số hai biến, hoặc để tìm điểm cực trị của nó, người ta thường vẽ các *level set* thay vì vẽ các mặt trong không gian ba chiều. <FigRef figs="23.12">Hình 23.12</FigRef> minh hoạ một vài ví dụ về các *level set*. Ở hàng trên, các *đường* *level set* là các *đường* *khép kín*. Khi các *đường* kín này *tập trung nhỏ dần* ở một *điểm* thì các *điểm* đó là các *điểm* cực trị. Với các hàm convex như trong ba ví dụ này, chỉ có một *điểm* cực trị và đó cũng là *điểm* làm cho hàm số đạt giá trị nhỏ nhất (*global optimal*). Nếu *để ý*, bạn sẽ thấy các *đường* *khép kín* này tạo thành *biên* của các *tập lồi*. Ở hàng dưới, các *đường* không phải *khép kín*. <FigRef figs="23.12">Hình 23.12d</FigRef> minh hoạ các *level set* của một hàm tuyến tính $f(x, y) = x + y$, và đó là một hàm *convex*. <FigRef figs="23.12">Hình 23.12e</FigRef> cũng minh hoạ các *level set* của một hàm lồi (chúng ta sẽ sớm thấy chứng minh) nhưng các *level set* là các *đường* *không kín*. Hàm này có chứa $\log$ nên tập xác định là *góc phần tư thứ nhất* tương ứng với các *tọa độ dương* (*chú ý* rằng tập hợp các điểm có tọa độ dương cũng là một *tập lồi* vì nó là một polyhedron). Các *đường* *không kín* này nếu kết hợp với trục $\mathrm{O}x, \mathrm{O}y$ sẽ tạo thành *biên* của các *tập lồi*. <FigRef figs="23.12">Hình 23.12f</FigRef> minh hoạ các *level set* của một hàm hyperbolic, hàm này không phải là một hàm lồi.

<figure id="fig-23-12">
  <img src="/figures/ch23/fig-23-12.jpg" alt="Hình 23.12 Ví dụ về các level set">
  <figcaption><strong>Hình 23.12:</strong> Ví dụ về các <em>level set</em>. Các đường màu càng xanh đậm thì tương ứng với các giá trị càng nhỏ, các đường màu càng đỏ đậm thì tương ứng các giá trị càng lớn.</figcaption>
</figure>

### 23.3.5 α–sublevel sets

<CalloutBox type="definition" title="Định nghĩa 23.8: α–sublevel set">

$\alpha$–*sublevel set* của một hàm số $f : \mathbb{R}^n \to \mathbb{R}$ là một tập hợp được định nghĩa bởi

$$\mathcal{C}_\alpha = \{\mathbf{x} \in \mathbf{dom}\,f | f(\mathbf{x}) \le \alpha\}$$

</CalloutBox>

Diễn đạt bằng lời, một $\alpha$–*sublevel set* của một hàm số $f(.)$ là tập hợp các điểm trong tập xác định của $f(.)$ mà tại đó hàm số đạt giá trị không lớn hơn $\alpha$.

Quay lại với <FigRef figs="23.12">Hình 23.12</FigRef>, hàng trên, các $\alpha$–sublevel sets chính là các *hình lồi* được bao bởi các *level set*. Ở <FigRef figs="23.12">Hình 23.12d</FigRef>, các $\alpha$–sublevel sets chính là phần *nửa mặt phẳng* phía dưới xác định bởi các *đường thẳng* *level set*. Ở <FigRef figs="23.12">Hình 23.12e</FigRef>, các $\alpha$–sublevel set chính là các *vùng* *bị giới hạn* bởi các *trục tọa độ* và các *đường* *level set*. Ở <FigRef figs="23.12">Hình 23.12f</FigRef>, các $\alpha$–sublevel set hơi *khó tưởng tượng* *một chút*. Với $\alpha > 0$, các *level sets* là các *đường* *màu vàng* hoặc *đỏ*, các $\alpha$–sublevel set tương ứng là *phần nằm giữa* các *đường* *cùng màu*. Các *vùng* này, có thể *dễ nhận thấy*, là *không lồi*.

<CalloutBox type="theorem" title="Định lý 23.2">

Nếu một hàm số là *lồi* thì *mọi* $\alpha$–sublevel set của nó là *lồi*. Điều *ngược lại* *chưa chắc* đã đúng, tức nếu các $\alpha$–sublevel set của một hàm số là *lồi* thì hàm số đó *chưa chắc* đã *lồi*.

</CalloutBox>

Điều này chỉ ra rằng nếu tồn tại một giá trị $\alpha$ sao cho một $\alpha$–sublevel set của một hàm số là *không lồi* (nonconvex), thì hàm số đó là *không lồi* (*chú ý*: *không lồi* không có nghĩa là concave). Vì vậy, hàm hyperbolic không phải là một hàm lồi. Các ví dụ ở <FigRef figs="23.12">Hình 23.12</FigRef>, trừ <FigRef figs="23.12">Hình 23.12f</FigRef>, đều tương ứng với các hàm lồi.

Xét một ví dụ về việc một hàm số không *convex* nhưng *mọi* $\alpha$–sublevel sets là *convex*. Hàm $f(x, y) = -e^{x+y}$ có *mọi* $\alpha$–sublevel set là một *nửa mặt phẳng* – là *convex*, nhưng nó không phải là *convex* (trong trường hợp này nó là *concave*).

<FigRef figs="23.13">Hình 23.13</FigRef> là một ví dụ khác về việc một hàm số có *mọi* $\alpha$–sublevel set là *lồi* nhưng không phải là một hàm lồi. *Mọi* $\alpha$–sublevel set của hàm số này đều là các *hình tròn* – *lồi*, nhưng hàm số đó không phải là *lồi*. Vì có thể tìm được hai *điểm* trên mặt này sao cho *đoạn thẳng* nối hai *điểm* *nằm hoàn toàn phía dưới* của mặt. Chẳng hạn, *đoạn thẳng* nối một *điểm* ở *cánh* và một *điểm* ở *đáy* không *nằm hoàn toàn phía trên* của mặt.

<figure id="fig-23-13">
  <img src="/figures/ch23/fig-23-13.jpg" alt="Hình 23.13 Mọi sublevel set lồi nhưng hàm không lồi">
  <figcaption><strong>Hình 23.13:</strong> Mọi <em>alpha-sublevel sets</em> là <em>convex sets</em> nhưng hàm số là <em>nonconvex</em>.</figcaption>
</figure>

Những hàm số có tập xác định là một tập lồi và có *mọi* $\alpha$–sublevel set là *lồi* được gọi chung là *quasiconvex*. *Mọi* hàm *convex* đều *quasiconvex* nhưng *ngược lại* không đúng. Định nghĩa chính thức của *quasiconvex function* được phát biểu như sau

<CalloutBox type="definition" title="Định nghĩa 23.9: Quasiconvex function">

Một hàm số $f : \mathcal{C} \to \mathbb{R}$ với $\mathcal{C}$ là một *tập con lồi* của $\mathbb{R}^n$ được gọi là *quasiconvex* nếu với *mọi* $\mathbf{x}, \mathbf{y} \in \mathcal{C}$ và *mọi* $\theta \in [0, 1]$, ta có:

$$f(\theta\mathbf{x} + (1 - \theta)\mathbf{y}) \le \max\{f(\mathbf{x}), f(\mathbf{y})\}$$

</CalloutBox>

Định nghĩa này khác với định nghĩa về *convex function* một chút ở việc sử dụng hàm max.

### 23.3.6 Kiểm tra tính chất lồi dựa vào đạo hàm.

Có một cách để nhận biết một hàm số khả vi có là hàm lồi hay không dựa vào các đạo hàm bậc nhất hoặc bậc hai của nó. Tất nhiên là trong trường hợp các đạo hàm đó tồn tại.

#### First-order condition

Trước hết chúng ta định nghĩa *phương trình mặt tiếp tuyến* của một hàm số $f$ khả vi tại một *điểm* nằm trên đồ thị *(mặt)* của hàm số đó $(x_0, f(x_0))$. Với hàm một biến, *phương trình tiếp tuyến* tại *điểm* có hoành độ $(x_0, f(x_0))$ là

$$y = f'(x_0)(x - x_0) + f(x_0)$$

Với hàm nhiều biến, đặt $\nabla f(\mathbf{x}_0)$ là *gradient* của hàm số $f$ tại *điểm* $\mathbf{x}_0$, phương trình *mặt tiếp tuyến* được cho bởi:

$$y = \nabla f(\mathbf{x}_0)^T(\mathbf{x} - \mathbf{x}_0) + f(\mathbf{x}_0)$$

<CalloutBox type="theorem" title="First-order condition">

*Giả sử hàm số $f$ có tập xác định là lồi, có đạo hàm tại mọi điểm trên tập xác định đó. Khi đó, hàm số $f$ là lồi nếu và chỉ nếu với mọi $\mathbf{x}, \mathbf{x}_0$ trên tập xác định của hàm số đó, ta có:*

$$f(\mathbf{x}) \ge f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^T(\mathbf{x} - \mathbf{x}_0) \tag{23.3}$$

</CalloutBox>

Tương tự như thế, một hàm số là *strictly convex* nếu dấu bằng trong (23.3) xảy ra khi và chỉ khi $\mathbf{x} = \mathbf{x}_0$.

Nói một cách trực quan hơn, một hàm số là *lồi* nếu *mặt tiếp tuyến* tại một *điểm* bất kỳ trên đồ thị của hàm số đó **không nằm trên** đồ thị đó.

$f$ is differentiable with convex domain

$f$ is convex iff $f(\mathbf{x}) \ge f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^T(\mathbf{x} - \mathbf{x}_0), \forall \mathbf{x}, \mathbf{x}_0 \in \mathbf{dom}\,f$

<FigRef figs="23.14">Hình 23.14</FigRef> minh hoạ đồ thị của một hàm lồi và một hàm không lồi.

<FigRef figs="23.14">Hình 23.14a</FigRef> mô tả một hàm lồi.

<FigRef figs="23.14">Hình 23.14b</FigRef> mô tả một hàm không lồi vì đồ thị của nó vừa *nằm trên*, vừa *nằm dưới* đường thẳng tiếp tuyến.

<figure id="fig-23-14">
  <img src="/figures/ch23/fig-23-14.jpg" alt="Hình 23.14 Kiểm tra tính lồi bằng đạo hàm bậc nhất">
  <figcaption><strong>Hình 23.14:</strong> Kiểm tra tính <em>convexity</em> dựa vào đạo hàm bậc nhất. Trái: hàm lồi vì tiếp tuyến tại mọi điểm đều nằm dưới đồ thị hàm số đó, phải: hàm không lồi.</figcaption>
</figure>

**Ví dụ:** Nếu ma trận đối xứng $\mathbf{A}$ là *xác định dương* thì hàm số $f(\mathbf{x}) = \mathbf{x}^T\mathbf{Ax}$ là *lồi*.

*Chứng minh: Đạo hàm bậc nhất của $f(\mathbf{x})$ là $\nabla f(\mathbf{x}) = 2\mathbf{Ax}$. Vậy first-order condition có thể viết dưới dạng (chú ý rằng $\mathbf{A}$ là một ma trận đối xứng):*

$$
\begin{aligned}
\mathbf{x}^T\mathbf{Ax} &\ge 2(\mathbf{Ax}_0)^T(\mathbf{x} - \mathbf{x}_0) + \mathbf{x}_0^T\mathbf{Ax}_0 \\
\Leftrightarrow \mathbf{x}^T\mathbf{Ax} &\ge 2\mathbf{x}_0^T\mathbf{Ax} - \mathbf{x}_0^T\mathbf{Ax}_0 \\
\Leftrightarrow (\mathbf{x} - \mathbf{x}_0)^T\mathbf{A}(\mathbf{x} - \mathbf{x}_0) &\ge 0
\end{aligned}
$$

Bất đẳng thức cuối cùng là *đúng* dựa trên định nghĩa của một ma trận *xác định dương*. Vậy hàm số $f(\mathbf{x}) = \mathbf{x}^T\mathbf{Ax}$ là một hàm lồi. <span class="qed">$\square$</span>

#### Second-order condition

Với hàm nhiều biến, tức biến là một vector, giả sử có chiều là $d$, đạo hàm bậc nhất của nó là một vector cũng có chiều là $d$. Đạo hàm bậc hai của nó là một ma trận vuông có chiều là $d \times d$. Đạo hàm bậc hai của hàm số $f(\mathbf{x})$, còn được gọi là *Hessian*, được ký hiệu là $\nabla^2 f(\mathbf{x})$.

<CalloutBox type="theorem" title="Second-order condition">

*Một hàm số có đạo hàm bậc hai là convex nếu $\mathbf{dom}\,f$ là convex và Hessian của nó là một ma trận nửa xác định dương với mọi $\mathbf{x}$ trong tập xác định:*

$$\nabla^2 f(\mathbf{x}) \succeq 0.$$

</CalloutBox>

Nếu Hessian của một hàm số là một ma trận *xác định dương* thì hàm số đó là *strictly convex*. Tương tự, nếu Hessian là một ma trận *xác định âm* thì hàm số đó là *strictly concave*.

Với hàm số một biến $f(x)$, điều kiện này *tương đương* với $f''(x) \ge 0$ với *mọi* $x$ thuộc tập xác định (và tập xác định là *lồi*).

#### Ví dụ:

- Hàm *negative entropy* $f(x) = x\log(x)$ là *strictly convex* vì tập xác định là $x > 0$ là một tập lồi và $f''(x) = 1/x$ là một *số dương* với *mọi* $x$ thuộc tập xác định.
- Hàm $f(x) = x^2 + 5\sin(x)$ không là hàm lồi vì đạo hàm bậc hai $f''(x) = 2 - 5\sin(x)$ có thể *nhận giá trị âm*.
- Hàm *cross entropy* là một hàm *strictly convex*. Xét ví dụ đơn giản với chỉ hai xác suất $x$ và $1 - x$ với $a$ là một *hằng số* thuộc đoạn $[0, 1]$ và $0 < x < 1$: $f(x) = -(a\log(x) + (1 - a)\log(1 - x))$ có đạo hàm bậc hai là $\frac{a}{x^2} + \frac{1-a}{(1-x)^2}$ là một *số dương*.
- Nếu $\mathbf{A}$ là một ma trận *xác định dương* thì $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T\mathbf{Ax}$ là *lồi* vì $\mathbf{A}$ chính là Hessian của nó.
- Xét hàm số *negative entropy* với hai biến: $f(x, y) = x\log(x) + y\log(y)$ trên tập các giá trị dương của $x$ và $y$. Hàm số này có đạo hàm bậc nhất là $[\log(x) + 1, \log(y) + 1]^T$ và Hessian là $\begin{bmatrix} 1/x & 0 \\ 0 & 1/y \end{bmatrix}$, một ma trận *đường chéo* với các thành phần trên *đường chéo* là *dương* nên là một ma trận *xác định dương*. Vậy *negative entropy* là một hàm strictly convex.

Ngoài ra còn nhiều tính chất thú vị của các *hàm lồi*, các bạn được khuyến khích đọc thêm Chương 3 của cuốn Convex Optimization [BV04].

## 23.4 Tóm tắt {#tom-tat}

- Machine learning và tối ưu có quan hệ *mật thiết* với nhau. Trong tối ưu, *tối ưu lồi* là *quan trọng nhất*.
- Trong một tập lồi, *mọi* *đoạn thẳng* nối hai *điểm* bất kỳ trong tập đó sẽ *nằm hoàn toàn* trong tập đó. Tập hợp các *giao điểm* của các *tập lồi* là một *tập lồi*.
- Một hàm số là *lồi* nếu *đoạn thẳng* nối hai *điểm* bất kỳ trên đồ thị hàm số đó *không nằm dưới* đồ thị đó.
- Một hàm số khả vi là *lồi* nếu tập xác định của nó là *lồi* nếu *mặt tiếp tuyến* tại một *điểm* bất kỳ *không nằm phía trên* đồ thị của hàm số đó.
- Các norms là các *hàm lồi*, được sử dụng nhiều trong tối ưu.

[^1]: Xem *Infimum and Supremum* – Wikipedia (<https://goo.gl/AsX4oM>)
