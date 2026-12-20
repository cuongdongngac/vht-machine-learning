---
title: "Chương 21: Principal component analysis"
description: "Chương 21: Principal component analysis — ý tưởng, hàm mất mát, quan hệ với SVD, eigenface, abnormal detection."
---

# Chương 21: Principal component analysis

## 21.1 Principal component analysis {#principal-component-analysis}

### 21.1.1 Ý tưởng

Giả sử dữ liệu ban đầu là $\mathbf{x} \in \mathbb{R}^D$ và dữ liệu đã được giảm chiều là $\mathbf{z} \in \mathbb{R}^K$ với $K < D$. Cách đơn giản nhất để giảm chiều dữ liệu từ $D$ về $K < D$ là chỉ giữ lại $K$ phần tử *quan trọng nhất*. Có hai câu hỏi lập tức được đặt ra ở đây. Thứ nhất, làm thế nào để xác định *tầm quan trọng* của mỗi chiều dữ liệu? Thứ hai, nếu tầm quan trọng của các chiều dữ liệu là như nhau, ta cần bỏ đi những chiều nào?

Để trả lời câu hỏi thứ nhất, ta hãy quan sát <FigRef figs="21.1">Hình 21.1a</FigRef>. Giả sử các điểm dữ liệu có thành phần thứ hai (phương đứng) giống hệt nhau hoặc sai khác nhau rất ít (phương sai nhỏ). Như vậy, thành phần này hoàn toàn có thể được lược bỏ đi, và ta ngầm hiểu rằng nó sẽ được xấp xỉ bằng kỳ vọng của thành phần đó trên toàn bộ các điểm dữ liệu. Ngược lại, việc làm này nếu được áp dụng lên thành phần thứ nhất (phương ngang) sẽ khiến *lượng thông tin* bị mất đi rất nhiều do sai số xấp xỉ là quá lớn. Lượng thông tin theo mỗi thành phần, vì vậy, có thể được đo bằng phương sai của dữ liệu trên thành phần đó. Tổng lượng thông tin có thể được coi là tổng phương sai trên toàn bộ các thành phần. Lấy một ví dụ về việc có hai camera được đặt dùng để chụp một con người, một camera đặt phía trước người và một camera đặt trên đầu. Rõ ràng, hình ảnh thu được từ camera đặt phía trước người mang nhiều thông tin hơn so với hình ảnh nhìn từ phía trên đầu. Vì vậy, bức ảnh chụp từ phía trên đầu có thể được bỏ qua mà không có quá nhiều thông tin về hình dáng của người đó bị mất.

Câu hỏi thứ hai tương ứng với trường hợp <FigRef figs="21.1">Hình 21.1b</FigRef>. Trong cả hai chiều, phương sai của dữ liệu đều lớn; việc bỏ đi một trong hai chiều đều dẫn đến việc lượng thông tin bị mất đi là lớn. Tuy nhiên, quan sát ban đầu của chúng ta là nếu xoay trục tọa độ đi một góc phù hợp, một trong hai chiều dữ liệu có thể được giảm đi vì dữ liệu có xu hướng phân bố xung quanh một đường thẳng.

<figure id="fig-21-1">
  <img src="/figures/ch21/fig-21-1.jpg" alt="Hình 21.1 Phương sai dữ liệu hai chiều">
  <figcaption><strong>Hình 21.1:</strong> Ví dụ về phương sai của dữ liệu trong không gian hai chiều. (a) Chiều thứ hai có phương sai (tỉ lệ với độ rộng của đường hình chuông) nhỏ hơn chiều thứ nhất. (b) Cả hai chiều có phương sai đáng kể. Phương sai của mỗi chiều là phương sai của thành phần tương ứng được lấy trên toàn bộ dữ liệu. Phương sai tỉ lệ thuận với độ phân tán của dữ liệu.</figcaption>
</figure>

<figure id="fig-21-2">
  <img src="/figures/ch21/fig-21-2.jpg" alt="Hình 21.2 Ý tưởng chính của PCA">
  <figcaption><strong>Hình 21.2:</strong> Ý tưởng chính của PCA: Tìm một hệ trực chuẩn mới sao cho trong hệ này, các thành phần quan trọng nhất nằm trong <em>K</em> thành phần đầu tiên.</figcaption>
</figure>

Principal component analysis (PCA) là một phương pháp đi tìm một phép xoay trục tọa độ để được một hệ trục tọa độ mới sao cho trong hệ mới này, thông tin của dữ liệu chủ yếu tập trung ở một vài thành phần. Phần còn lại chứa ít thông tin hơn có thể được lược bỏ.

Phép xoay trục tọa độ có liên hệ chặt chẽ tới hệ trực chuẩn và ma trận trực giao (xem Mục 1.9 và 1.10). Giả sử hệ cơ sở trực chuẩn mới là $\mathbf{U}$ (mỗi cột của $\mathbf{U}$ là một vector đơn vị cho một chiều) và chúng ta muốn giữ lại $K$ tọa độ trong hệ cơ sở mới này. Không mất tính tổng quát, giả sử đó là $K$ thành phần đầu tiên. Quan sát <FigRef figs="21.2">Hình 21.2</FigRef> với cơ sở mới $\mathbf{U} = [\mathbf{U}_K, \hat{\mathbf{U}}_K]$ là một hệ trực chuẩn với $\mathbf{U}_K$ là ma trận con tạo bởi $K$ cột đầu tiên của $\mathbf{U}$.

Với cơ sở mới này, ma trận dữ liệu có thể được viết thành

$$\mathbf{X} = \mathbf{U}_K\mathbf{Z} + \hat{\mathbf{U}}_K\mathbf{Y} \tag{21.1}$$

Từ đây ta cũng suy ra

$$\begin{bmatrix} \mathbf{Z} \\ \mathbf{Y} \end{bmatrix} = \begin{bmatrix} \mathbf{U}_K^T \\ \hat{\mathbf{U}}_K^T \end{bmatrix} \mathbf{X} \Rightarrow \mathbf{Z} = \mathbf{U}_K^T\mathbf{X}$$

$$\mathbf{Y} = \hat{\mathbf{U}}_K^T\mathbf{X} \tag{21.2}$$

Mục đích của PCA là đi tìm ma trận trực giao $\mathbf{U}$ sao cho phần lớn thông tin được giữ lại ở phần màu xanh $\mathbf{U}_K\mathbf{Z}$ và phần màu đỏ $\hat{\mathbf{U}}_K\mathbf{Y}$ sẽ được lược bỏ và thay bằng một ma trận không phụ thuộc vào từng điểm dữ liệu. Cụ thể, ta sẽ xấp xỉ $\mathbf{Y}$ bởi một ma trận có toàn bộ các cột là như nhau. *Chú ý rằng các cột này có thể phụ thuộc vào dữ liệu huấn luyện nhưng không phụ thuộc vào dữ liệu kiểm thử.* Gọi mỗi cột đó là $\mathbf{b}$ và có thể coi nó là bias, khi đó, ta sẽ xấp xỉ $\mathbf{Y} \approx \mathbf{b1}^T$, trong đó $\mathbf{1}^T \in \mathbb{R}^{1 \times N}$ là một vector hàng có toàn bộ các phần tử bằng 1. Giả sử đã tìm được $\mathbf{U}$, ta cần tìm $\mathbf{b}$ thoả mãn:

$$\mathbf{b} = \arg\min_{\mathbf{b}} \|\mathbf{Y} - \mathbf{b1}^T\|_F^2 = \arg\min_{\mathbf{b}} \|\hat{\mathbf{U}}_K^T\mathbf{X} - \mathbf{b1}^T\|_F^2 \tag{21.3}$$

Giải phương trình đạo hàm theo $\mathbf{b}$ của hàm mục tiêu bằng $\mathbf{0}$:

$$(\mathbf{b1}^T - \hat{\mathbf{U}}_K^T\mathbf{X})\mathbf{1} = 0 \Rightarrow N\mathbf{b} = \hat{\mathbf{U}}_K^T\mathbf{X1} \Rightarrow \mathbf{b} = \hat{\mathbf{U}}_K^T\mathbf{x} \tag{21.4}$$

ở đây ta đã sử dụng $\mathbf{1}^T\mathbf{1} = N$ và $\mathbf{x} = \frac{1}{N}\mathbf{X1}$ là vector trung bình của toàn bộ các cột của $\mathbf{X}$.

Với giá trị $\mathbf{b}$ tìm được này, dữ liệu ban đầu sẽ được xấp xỉ bởi

$$\mathbf{X} = \mathbf{U}_K\mathbf{Z} + \hat{\mathbf{U}}_K\mathbf{Y} \approx \mathbf{U}_K\mathbf{Z} + \hat{\mathbf{U}}_K\mathbf{b1}^T = \mathbf{U}_K\mathbf{Z} + \hat{\mathbf{U}}_K\hat{\mathbf{U}}_K^T\bar{\mathbf{x}}\mathbf{1}^T, \tilde{\mathbf{X}} \tag{21.5}$$

### 21.1.2 Hàm mất mát

Hàm mất mát của PCA có thể được coi như sai số của phép xấp xỉ, và được định nghĩa là

$$\frac{1}{N}\|\mathbf{X} - \tilde{\mathbf{X}}\|_F^2 = \frac{1}{N}\|\hat{\mathbf{U}}_K\mathbf{Y} - \hat{\mathbf{U}}_K\hat{\mathbf{U}}_K^T\bar{\mathbf{x}}\mathbf{1}^T\|_F^2 = \frac{1}{N}\|\hat{\mathbf{U}}_K\hat{\mathbf{U}}_K^T\mathbf{X} - \hat{\mathbf{U}}_K\hat{\mathbf{U}}_K^T\bar{\mathbf{x}}\mathbf{1}^T\|_F^2$$

$$= \frac{1}{N}\|\hat{\mathbf{U}}_K\hat{\mathbf{U}}_K^T(\mathbf{X} - \mathbf{x1}^T)\|_F^2, J \tag{21.6}$$

Chú ý rằng, nếu các cột của một ma trận $\mathbf{V}$ bất kỳ tạo thành một hệ trực chuẩn thì với một ma trận $\mathbf{W}$ bất kỳ, ta luôn có

$$\|\mathbf{VW}\|_F^2 = \text{trace}(\mathbf{W}^T\mathbf{V}^T\mathbf{VW}) = \text{trace}(\mathbf{W}^T\mathbf{W}) = \|\mathbf{W}\|_F^2 \tag{21.7}$$

Đặt $\hat{\mathbf{X}} = \mathbf{X} - \mathbf{x1}^T$. Ma trận này có được bằng cách trừ mỗi cột (mỗi điểm dữ liệu) của $\mathbf{X}$ đi trung bình các cột của nó. Ta gọi ma trận này $\hat{\mathbf{X}}$ là *zero-corrected data* hoặc *dữ liệu đã được chuẩn hoá*. Có thể nhận thấy $\hat{\mathbf{x}}_n = \mathbf{x}_n - \bar{\mathbf{x}}, \forall n = 1, 2, \dots, N$.

Vì vậy hàm mất mát trong (21.6) có thể được viết lại thành:

$$J = \frac{1}{N}\|\hat{\mathbf{U}}_K^T\hat{\mathbf{X}}\|_F^2 = \frac{1}{N}\|\hat{\mathbf{X}}^T\hat{\mathbf{U}}_K\|_F^2 = \frac{1}{N}\sum_{i=K+1}^{D} \|\hat{\mathbf{X}}^T\mathbf{u}_i\|_2^2 \tag{21.8}$$

$$= \frac{1}{N}\sum_{i=K+1}^{D} \mathbf{u}_i^T\hat{\mathbf{X}}\hat{\mathbf{X}}^T\mathbf{u}_i = \sum_{i=K+1}^{D} \mathbf{u}_i^T\mathbf{Su}_i \tag{21.9}$$

với $\mathbf{S} = \frac{1}{N}\hat{\mathbf{X}}\hat{\mathbf{X}}^T$ là ma trận hiệp phương sai của dữ liệu và luôn là một ma trận nửa xác định dương (xem Mục 3.1.7).

Công việc còn lại là tìm các $\mathbf{u}_i$ để mất mát là nhỏ nhất. Trước hết, chúng ta có một nhận xét thú vị. Với ma trận $\mathbf{U}$ trực giao bất kỳ, thay $K = 0$ vào (21.9) ta có

$$L = \sum_{i=1}^{D} \mathbf{u}_i^T\mathbf{Su}_i = \frac{1}{N}\|\hat{\mathbf{X}}^T\mathbf{U}\|_F^2 = \frac{1}{N}\text{trace}(\hat{\mathbf{X}}^T\mathbf{UU}^T\hat{\mathbf{X}}) \tag{21.10}$$

$$= \frac{1}{N}\text{trace}(\hat{\mathbf{X}}^T\hat{\mathbf{X}}) = \frac{1}{N}\text{trace}(\hat{\mathbf{X}}\hat{\mathbf{X}}^T) = \text{trace}(\mathbf{S}) = \sum_{i=1}^{D} \lambda_i \tag{21.11}$$

Với $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_D \ge 0$ là các trị riêng của ma trận nửa xác định dương $\mathbf{S}$. Chú ý rằng các trị riêng này là thực và không âm[^1].

**Như vậy** $L$ **không phụ thuộc vào cách chọn ma trận trực giao** $\mathbf{U}$ và bằng tổng các phần tử trên đường chéo của $\mathbf{S}$. Nói cách khác, $L$ chính là tổng của các phương sai theo từng thành phần của dữ liệu ban đầu[^2].

Vì vậy, việc tối thiểu hàm mất mát $J$ được cho bởi (21.9) tương đương với việc tối đa

$$F = L - J = \sum_{i=1}^{K} \mathbf{u}_i^T\mathbf{Su}_i \tag{21.12}$$

### 21.1.3 Tối ưu hàm mất mát

Nghiệm của bài toán tối ưu hàm mất mát cho PCA được tìm dựa trên khẳng định sau đây.

<CalloutBox type="theorem">

*Nếu* $\mathbf{S}$ *là một ma trận nửa xác định dương, bài toán tối ưu*

$$\max_{\mathbf{U}_K} \sum_{i=1}^{K} \mathbf{u}_i^T\mathbf{Su}_i \tag{21.13}$$

*thoả mãn:*

$$\mathbf{U}_K^T\mathbf{U}_K = \mathbf{I} \tag{21.14}$$

*có nghiệm* $\mathbf{u}_1, \dots, \mathbf{u}_K$ *là các vector riêng ứng với* $K$ *trị riêng (kể cả lặp) lớn nhất của* $\mathbf{S}$. *Khi đó, giá trị của hàm mục tiêu là* $\sum_{i=1}^{K} \lambda_i$, *với* $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_D \ge 0$ *là các trị riêng của* $\mathbf{S}$.

</CalloutBox>

Khẳng định này có thể được chứng minh bằng quy nạp[^3].

<figure id="fig-21-3">
  <img src="/figures/ch21/fig-21-3.jpg" alt="Hình 21.3 PCA tìm hệ cơ sở trực chuẩn">
  <figcaption><strong>Hình 21.3:</strong> PCA có thể được coi là phương pháp đi tìm một hệ cơ sở trực chuẩn đóng vai trò một phép xoay, sao cho trong hệ cơ sở mới này, phương sai theo một số chiều nào đó là rất nhỏ, và ta có thể bỏ qua.</figcaption>
</figure>

Trị riêng lớn nhất $\lambda_1$ của ma trận hiệp phương sai $\mathbf{S}$ còn được gọi là *thành phần chính thứ nhất* (*the first principal component*), trị riêng thứ hai $\lambda_2$ còn được gọi là *thành phần chính thứ hai*, v.v.. Tên gọi *phân tích thành phần chính* (*principal component analysis*) bắt nguồn từ đây. Ta chỉ giữ lại $K$ thành phần chính đầu tiên khi giảm chiều dữ liệu dùng PCA.

<FigRef figs="21.3">Hình 21.3</FigRef> minh hoạ các thành phần chính với dữ liệu hai chiều. Trong không gian ban đầu với các vector cơ sở màu đen $\mathbf{e}_1, \mathbf{e}_2$, phương sai theo mỗi chiều dữ liệu (độ rộng của các hình chuông màu lục) đều lớn. Trong không gian mới với các vector cơ sở màu đỏ $\mathbf{u}_1, \mathbf{u}_2$, phương sai theo chiều thứ hai $\hat{\sigma}_2$ rất nhỏ so với $\hat{\sigma}_1$. Điều này nghĩa là khi chiếu dữ liệu lên $\mathbf{u}_2$ ta được các điểm rất gần nhau và gần với giá trị trung bình theo chiều đó. Trong trường hợp này, giá trị trung bình theo mọi chiều bằng 0 nên ta có thể thay thế tọa độ theo chiều $\mathbf{u}_2$ bằng 0. Rõ ràng là nếu dữ liệu có phương sai càng nhỏ theo một chiều nào đó thì khi xấp xỉ chiều đó bằng một hằng số, sai số xấp xỉ càng nhỏ. PCA thực chất là đi tìm một phép xoay tương ứng với một ma trận trực giao sao cho trong hệ tọa độ mới, tồn tại các chiều có phương sai nhỏ mà ta có thể bỏ qua; ta chỉ cần giữ lại các chiều/thành phần khác quan trọng hơn. Như đã khẳng định ở trên, tổng phương sai theo mọi chiều trong hệ cơ sở nào cũng là như nhau và bằng tổng các trị riêng của ma trận hiệp phương sai. Vì vậy, PCA còn được coi là phương pháp giảm số chiều dữ liệu sao tổng phương sai còn lại là lớn nhất.

## 21.2 Các bước thực hiện PCA {#cac-buoc-pca}

Từ các suy luận phía trên, ta có thể tóm tắt lại các bước trong PCA như sau:

1. Tính vector kỳ vọng của toàn bộ dữ liệu: $\bar{\mathbf{x}} = \frac{1}{N}\sum_{n=1}^{N} \mathbf{x}_n$.
2. Trừ mỗi điểm dữ liệu đi vector kỳ vọng của toàn bộ dữ liệu để được dữ liệu chuẩn hoá:

$$\hat{\mathbf{x}}_n = \mathbf{x}_n - \bar{\mathbf{x}} \tag{21.15}$$

3. Đặt $\hat{\mathbf{X}} = [\hat{\mathbf{x}}_1, \hat{\mathbf{x}}_2, \dots, \hat{\mathbf{x}}_N]$ là ma trận dữ liệu chuẩn hoá, tính ma trận hiệp phương sai

$$\mathbf{S} = \frac{1}{N}\hat{\mathbf{X}}\hat{\mathbf{X}}^T \tag{21.16}$$

4. Tính các trị riêng và vector riêng tương ứng có $\ell_2$ norm bằng 1 của ma trận này, sắp xếp chúng theo thứ tự giảm dần của trị riêng.
5. Chọn $K$ vector riêng ứng với $K$ trị riêng lớn nhất để xây dựng ma trận $\mathbf{U}_K$ có các cột tạo thành một hệ trực giao. $K$ vectors này, còn được gọi là các thành phần chính, tạo thành một không gian con *gần* với phân bố của dữ liệu ban đầu đã chuẩn hoá.
6. Chiếu dữ liệu ban đầu đã chuẩn hoá $\hat{\mathbf{X}}$ xuống không gian con tìm được.
7. Dữ liệu mới chính là tọa độ của các điểm dữ liệu trên không gian mới: $\mathbf{Z} = \mathbf{U}_K^T\hat{\mathbf{X}}$.

Dữ liệu ban đầu có thể tính được xấp xỉ theo dữ liệu mới bởi $\mathbf{x} \approx \mathbf{U}_K\mathbf{Z} + \bar{\mathbf{x}}$.

Một điểm dữ liệu mới $\mathbf{v} \in \mathbb{R}^D$ (có thể không nằm trong tập huấn luyện) sẽ được giảm chiều bằng PCA theo công thức $\mathbf{w} = \mathbf{U}_K^T(\mathbf{v} - \mathbf{x}) \in \mathbb{R}^K$. Ngược lại, nếu biết $\mathbf{w}$, ta có thể xấp xỉ $\mathbf{v}$ bởi $\mathbf{U}_K\mathbf{w} + \mathbf{x}$. Các bước thực hiện PCA được minh hoạ trong <FigRef figs="21.4">Hình 21.4</FigRef>.

<figure id="fig-21-4">
  <img src="/figures/ch21/fig-21-4.jpg" alt="Hình 21.4 Các bước thực hiện PCA">
  <figcaption><strong>Hình 21.4:</strong> Các bước thực hiện PCA.</figcaption>
</figure>

## 21.3 Mối quan hệ giữa PCA và SVD {#pca-va-svd}

Giữa PCA và SVD có mối quan hệ đặc biệt với nhau. Để nhận ra điều này, tôi xin được nhắc lại hai điểm đã trình bày sau đây:

### 21.3.1 SVD cho bài toán xấp xỉ low-rank tốt nhất

Nghiệm $\mathbf{A}$ của bài toán xấp xỉ một ma trận bởi một ma trận có rank không vượt quá $K$:

$$\min_{\mathbf{A}} \|\mathbf{X} - \mathbf{A}\|_F \tag{21.17}$$

thoả mãn: $\text{rank}(\mathbf{A}) = K$

chính là truncated SVD của $\mathbf{A}$.

Cụ thể, nếu SVD của $\mathbf{X} \in \mathbb{R}^{D \times N}$ là

$$\mathbf{X} = \mathbf{U\Sigma V}^T \tag{21.18}$$

với $\mathbf{U} \in \mathbb{R}^{D \times D}$ và $\mathbf{V} \in \mathbb{R}^{N \times N}$ là các ma trận trực giao, và $\mathbf{\Sigma} \in \mathbb{R}^{D \times N}$ là ma trận đường chéo (không nhất thiết vuông) với các phần tử trên đường chéo không âm giảm dần. Nghiệm của bài toán (21.17) chính là:

$$\mathbf{A} = \mathbf{U}_K\mathbf{\Sigma}_K\mathbf{V}_K^T \tag{21.19}$$

với $\mathbf{U}_K \in \mathbb{R}^{D \times K}$ và $\mathbf{V}_K \in \mathbb{R}^{N \times K}$ là các ma trận tạo bởi $K$ cột đầu tiên của $\mathbf{U}$ và $\mathbf{V}$, và $\mathbf{\Sigma}_K \in \mathbb{R}^{K \times K}$ là ma trận đường chéo con ứng với $K$ hàng đầu tiên và $K$ cột đầu tiên của $\mathbf{\Sigma}$.

### 21.3.2 Ý tưởng của PCA

Trong PCA, như đã chứng minh ở (21.5), PCA là bài toán đi tìm ma trận trực giao $\mathbf{U}$ và ma trận mô tả dữ liệu ở không gian thấp chiều $\mathbf{Z}$ sao cho việc xấp xỉ sau đây là tốt nhất:

$$\mathbf{X} \approx \tilde{\mathbf{X}} = \mathbf{U}_K\mathbf{Z} + \hat{\mathbf{U}}_K\hat{\mathbf{U}}_K^T\bar{\mathbf{x}}\mathbf{1}^T \tag{21.20}$$

với $\mathbf{U}_K, \hat{\mathbf{U}}_K$ lần lượt là các ma trận được tạo bởi $K$ cột đầu tiên và $D - K$ cột cuối cùng của ma trận trực giao $\mathbf{U}$, và $\bar{\mathbf{x}}$ là vector kỳ vọng của dữ liệu.

Giả sử rằng vector kỳ vọng $\bar{\mathbf{x}} = \mathbf{0}$. Khi đó, (21.20) tương đương với

$$\mathbf{X} \approx \tilde{\mathbf{X}} = \mathbf{U}_K\mathbf{Z} \tag{21.21}$$

Bài toán tối ưu của PCA sẽ trở thành:

$$\mathbf{U}_K, \mathbf{Z} = \arg\min_{\mathbf{U}_K, \mathbf{Z}} \|\mathbf{X} - \mathbf{U}_K\mathbf{Z}\|_F \tag{21.22}$$

thoả mãn: $\mathbf{U}_K^T\mathbf{U}_K = \mathbf{I}_K$

với $\mathbf{I}_K \in \mathbb{R}^{K \times K}$ là ma trận đơn vị trong không gian $K$ chiều, và điều kiện ràng buộc là để đảm bảo các cột của $\mathbf{U}_K$ tạo thành một hệ trực chuẩn.

### 21.3.3 Quan hệ giữa PCA và SVD

Bạn có nhận ra điểm tương đồng giữa hai bài toán tối ưu (21.17) và (21.22) với nghiệm của bài toán đầu tiên được cho trong (21.19)? Bạn có thể nhận ra ngay nghiệm của bài toán (21.22) chính là

$$\mathbf{U}_K\text{ trong (21.22)} = \mathbf{U}_K\text{ trong (21.19)}$$

$$\mathbf{Z}\text{ trong (21.22)} = \mathbf{\Sigma}_K\mathbf{V}_K^T\text{ trong (21.19)}$$

Vậy, nếu các điểm dữ liệu được biểu diễn bởi các cột của một ma trận, và trung bình cộng của mỗi hàng của ma trận đó bằng 0 (để cho vector trung bình bằng 0), thì nghiệm của bài toán PCA được rút ra trực tiếp từ truncated SVD của ma trận đó. Nói cách khác, việc đi tìm nghiệm cho PCA chính là việc giải một bài toán matrix factorization thông qua SVD.

## 21.4 Làm thế nào để chọn số chiều của dữ liệu mới {#chon-so-chieu}

Một câu hỏi được đặt ra là, làm thế nào để chọn ra giá trị $K$ – chiều của dữ liệu mới – với từng dữ liệu cụ thể?

Có một cách xác định $K$ là dựa trên việc *lượng thông tin muốn giữ lại*. Như đã trình bày, PCA còn được gọi là phương pháp tối đa *tổng phương sai được giữ lại*. Vậy ta có thể coi tổng các phương sai được giữ lại là lượng thông tin được giữ lại.

Nhắc lại rằng trong mọi hệ trục tọa độ, tổng phương sai của dữ liệu là như nhau và bằng tổng các trị riêng của ma trận hiệp phương sai $\sum_{i=1}^{D} \lambda_i$. Thêm nữa, PCA giúp giữ lại lượng thông tin (tổng các phương sai) là $\sum_{i=1}^{K} \lambda_i$. Vậy ta có thể coi biểu thức:

$$r_K = \frac{\sum_{i=1}^{K} \lambda_i}{\sum_{j=1}^{D} \lambda_j} \tag{21.23}$$

là tỉ lệ thông tin được giữ lại khi số chiều dữ liệu mới sau PCA là $K$. Như vậy, giả sử ta muốn giữ lại 99% dữ liệu, ta chỉ cần chọn $K$ là số tự nhiên nhỏ nhất sao cho $r_K \ge 0.99$.

Khi dữ liệu phân bố quanh một không gian con, các giá trị phương sai lớn nhất ứng với các $\lambda_i$ đầu tiên lớn hơn nhiều so với các phương sai còn lại. Khi đó, ta có thể chọn được $K$ khá nhỏ để đạt được $r_K \ge 0.99$.

## 21.5 Lưu ý về tính PCA trong các bài toán thực tế {#luu-y-thuc-te}

Có hai trường hợp trong thực tế mà chúng ta cần lưu ý về PCA. Trường hợp thứ nhất là lượng dữ liệu có được nhỏ hơn rất nhiều so với số chiều dữ liệu. Trường hợp thứ hai là khi lượng dữ liệu trong tập huấn luyện là rất lớn, có thể lên tới cả triệu. Việc tính toán ma trận hiệp phương sai và trị riêng đôi khi trở nên bất khả thi. Có những hướng giải quyết hiệu quả cho các trường hợp này.

Trong mục này, ta sẽ coi như dữ liệu đã được chuẩn hoá, tức đã được trừ đi vector kỳ vọng. Khi đó, ma trận hiệp phương sai sẽ là $\mathbf{S} = \frac{1}{N}\mathbf{XX}^T$.

### 21.5.1 Số chiều dữ liệu nhiều hơn số điểm dữ liệu

Đó là trường hợp $D > N$, tức ma trận dữ liệu $\mathbf{X}$ là một *ma trận cao*. Khi đó, số trị riêng khác không của ma trận hiệp phương sai $\mathbf{S}$ sẽ không vượt quá rank của nó, tức không vượt quá $N$. Vậy ta cần chọn $K \le N$ vì không thể chọn ra được nhiều hơn $N$ trị riêng khác 0 của một ma trận có rank bằng $N$.

Việc tính toán các trị riêng và vector riêng cũng có thể được thực hiện một cách hiệu quả dựa trên các tính chất sau đây:

**Tính chất 1:** Trị riêng của $\mathbf{A}$ cũng là trị riêng của $k\mathbf{A}$ với $k \ne 0$ bất kỳ. Điều này có thể được suy ra trực tiếp từ định nghĩa của trị riêng và vector riêng.

**Tính chất 2:** Trị riêng của $\mathbf{AB}$ cũng là trị riêng của $\mathbf{BA}$ với $\mathbf{A} \in \mathbb{R}^{d_1 \times d_2}, \mathbf{B} \in \mathbb{R}^{d_2 \times d_1}$ là các ma trận bất kỳ và $d_1, d_2$ là các số tự nhiên khác không bất kỳ.

Như vậy, thay vì tìm trị riêng của ma trận hiệp phương sai $\mathbf{S} \in \mathbb{R}^{D \times D}$, ta đi tìm trị riêng của ma trận $\mathbf{T} = \mathbf{X}^T\mathbf{X} \in \mathbb{R}^{N \times N}$ có số chiều nhỏ hơn (vì $N < D$).

**Tính chất 3:** Giả sử $(\lambda, \mathbf{u})$ là một cặp trị riêng - vector riêng của $\mathbf{T}$, thế thì $(\lambda, \mathbf{Xu})$ là một cặp trị riêng - vector riêng của $\mathbf{S}$. Thật vậy,

$$\mathbf{X}^T\mathbf{Xu} = \mathbf{Tu} = \lambda\mathbf{u} \Rightarrow (\mathbf{XX}^T)(\mathbf{Xu}) = \lambda(\mathbf{Xu}) \tag{21.24}$$

Dấu bằng thứ nhất xảy ra theo định nghĩa của trị riêng và vector riêng. Từ (21.24) ta suy ra **Tính chất 3**.

Như vậy, ta có thể hoàn toàn tính được trị riêng và vector riêng của ma trận hiệp phương sai $\mathbf{S}$ dựa trên một ma trận $\mathbf{T}$ có kích thước nhỏ hơn. Việc này trong nhiều trường hợp khiến thời gian tính toán giảm đi đáng kể.

### 21.5.2 Với các bài toán large-scale

Trong rất nhiều bài toán, cả $D$ và $N$ đều là các số rất lớn, đồng nghĩa với việc ta phải tìm trị riêng cho một ma trận rất lớn. Ví dụ, có một triệu bức ảnh 1000 × 1000 pixel, như vậy $D = N = 10^6$ là một số rất lớn, việc trực tiếp tính toán trị riêng và vector riêng cho ma trận hiệp phương sai là không khả thi. Tuy nhiên, có một phương pháp cho phép tính xấp xỉ các giá trị này một cách nhanh hơn. Phương pháp đó có tên là *power method* (<https://goo.gl/eBRPxH>).

## 21.6 Một vài ứng dụng của PCA {#ung-dung-pca}

Ứng dụng đầu tiên có thể thấy của PCA chính là việc giảm chiều dữ liệu, giúp việc lưu trữ và tính toán được thuận tiện hơn. Thực tế cho thấy, nhiều khi làm việc trên dữ liệu đã được giảm chiều mang lại kết quả tốt hơn so với dữ liệu gốc. Thứ nhất, có thể phần dữ liệu mang thông tin nhỏ bị lược đi chính là phần gây nhiễu, những thông tin quan trọng hơn đã được giữ lại. Thứ hai, số điểm dữ liệu nhiều khi ít hơn số chiều dữ liệu. Khi có quá ít dữ liệu và số chiều dữ liệu quá lớn, overfitting rất dễ xảy ra. Việc giảm chiều dữ liệu phần nào giúp khắc phục hiện tượng này.

Dưới đây là hai ví dụ về ứng dụng của PCA trong bài toán *face classification* và *anomaly detection* (*dò điểm bất thường*).

### 21.6.1 Eigenface

Eigenface từng là một trong các kỹ thuật phổ biến nhất trong bài toán nhận dạng khuôn mặt. Giả sử rằng vị trí các khuôn mặt đã được xác định trong ảnh và có kích thước như nhau, bài toán đặt ra là xác định đó là khuôn mặt của ai. Ý tưởng của eigenface là đi tìm một không gian có số chiều nhỏ hơn để mô tả mỗi khuôn mặt, từ đó sử dụng vector trong không gian thấp này như là vector đặc trưng đưa vào các bộ phân lớp. Điều đáng nói là một bức ảnh khuôn mặt có kích thước khoảng 200 × 200 sẽ có số chiều là 40k – là một số rất lớn, trong khi đó, vector đặc trưng thường chỉ có số chiều bằng vài trăm hoặc vài nghìn. Eigenface thực ra chính là PCA. Các eigenface chính là các vector riêng (eigenvector) ứng với các trị riêng lớn nhất của ma trận hiệp phương sai.

Trong phần này, chúng ta cùng làm một thí nghiệm nhỏ trên cơ sở dữ liệu Yale face database (<https://goo.gl/LNg8LS>). Các bức ảnh trong thí nghiệm này đã được căn chỉnh cho cùng với kích thước và khuôn mặt nằm trọn vẹn trong một hình chữ nhật có kích thước 116 × 98 pixel. Có tất cả 15 người khác nhau, mỗi người có 11 bức ảnh được chụp ở các điều kiện ánh sáng và cảm xúc khác nhau, bao gồm `'centerlight'`, `'glasses'`, `'happy'`, `'leftlight'`, `'noglasses'`, `'normal'`, `'rightlight'`, `'sad'`, `'sleepy'`, `'surprised'`, và `'wink'`. <FigRef figs="21.5">Hình 21.5</FigRef> minh hoạ các bức ảnh của người có id là 10.

<figure id="fig-21-5">
  <img src="/figures/ch21/fig-21-5.jpg" alt="Hình 21.5 Ảnh một người trong Yale Face Database">
  <figcaption><strong>Hình 21.5:</strong> Ví dụ về ảnh của một người trong Yale Face Database.</figcaption>
</figure>

Ta có thể thấy rằng số chiều dữ liệu là 116 × 98 = 11368 là một số khá lớn. Tuy nhiên, vì chỉ có tổng cộng 15 × 11 = 165 bức ảnh nên ta có thể nén các bức ảnh này về dữ liệu mới có chiều nhỏ hơn 165. Trong ví dụ này, chúng ta chọn $K = 100$.

Dưới đây là đoạn code thực hiện PCA cho toàn bộ dữ liệu. Ở đây chúng ta trực tiếp sử dụng PCA trong `sklearn`.

```python
import numpy as np
from scipy import misc                     # for loading image
np.random.seed(1)

# filename structure
path = 'unpadded/' # path to the database
ids = range(1, 16) # 15 persons
states = ['centerlight', 'glasses', 'happy', 'leftlight',
          'noglasses', 'normal', 'rightlight','sad',
          'sleepy', 'surprised', 'wink' ]
prefix = 'subject'
surfix = '.pgm'
# data dimension
h, w, K = 116, 98, 100 # hight, weight, new dim
D = h * w
N = len(states)*15
# collect all data
X = np.zeros((D,N))
cnt = 0
for person_id in range(1, 16):
    for state in states:
        fn = path + prefix + str(person_id).zfill(2) + '.' + state + surfix
        X[:, cnt] = misc.imread(fn).reshape(D)
        cnt += 1

# Doing PCA, note that each row is a datapoint
from sklearn.decomposition import PCA
pca = PCA(n_components=K) # K = 100
pca.fit(X.T)
# projection matrix
U = pca.components_.T
```

<figure id="fig-21-6">
  <img src="/figures/ch21/fig-21-6.jpg" alt="Hình 21.6 Các eigenfaces tìm được bằng PCA">
  <figcaption><strong>Hình 21.6:</strong> Các eigenfaces tìm được bằng PCA.</figcaption>
</figure>

Trong dòng `pca = PCA(n_components=K)`, nếu `n_components` là một số thực trong khoảng $(0, 1)$, PCA sẽ thực hiện việc tìm $K$ dựa trên biểu thức (21.23).

<FigRef figs="21.6">Hình 21.6</FigRef> biểu diễn 18 vector riêng đầu tiên (18 cột đầu tiên của $\mathbf{U}_K$) tìm được bằng PCA. Các vector đã được `reshape` về cùng kích thước như các bức ảnh gốc. Có một điều dễ nhận ra là các ảnh minh hoạ các vector thu được ít nhiều mang thông tin của mặt người. Thực tế, một khuôn mặt gốc sẽ được xấp xỉ như tổng có trọng số của các *khuôn mặt* này. Vì các vector riêng này đóng vai trò như cơ sở của không gian mới với ít chiều hơn, chúng còn được gọi là *khuôn mặt chính*, tức *eigenface*[^4].

Để xem mức độ hiệu quả của Eigenface, chúng ta thử minh hoạ các bức ảnh gốc và các bức ảnh được xấp xỉ bằng PCA, kết quả được cho như trên <FigRef figs="21.7">Hình 21.7</FigRef>.

<figure id="fig-21-7">
  <img src="/figures/ch21/fig-21-7.jpg" alt="Hình 21.7 Ảnh gốc và ảnh xấp xỉ bằng PCA">
  <figcaption><strong>Hình 21.7:</strong> Hàng trên: các ảnh gốc. Hàng dưới: các ảnh được <em>suy ra</em> từ eigenfaces. Ảnh ở hàng dưới có nhiều nhiễu nhưng vẫn mang những đặc điểm riêng mà mắt người có thể phân biệt được.</figcaption>
</figure>

Các khuôn mặt nhận được vẫn mang khá đầy đủ thông tin của các khuôn mặt gốc. Điều đáng nói hơn, các khuôn mặt trong hàng dưới được suy ra từ một vector 100 chiều, so với 11368 chiều như ở hàng trên.

Source code cho chương này có thể được tìm thấy tại <https://goo.gl/zQ3DSZ>.

### 21.6.2 Abnormal Detection

Ngoài các ứng dụng về nén và phân lớp, PCA còn được sử dụng trong nhiều lĩnh vực khác nhau. *Abnormal detection*, hay *outlier detection* (xác định các hiện tượng không bình thường) là một trong số đó [SCSC03, LCD04]. Thêm nữa, giả sử chúng ta không biết nhãn của các sự kiện này, tức ta đang làm việc với một bài toán không giám sát.

Ý tưởng cơ bản là các sự kiện bình thường có thể nằm gần một không gian con nào đó, trong khi các sự kiện bất thường thường nằm xa không gian con đó. Hơn nữa, vì là bất thường nên số lượng các sự kiện thuộc loại này là rất nhỏ so với các sự kiện bình thường. Như vậy, chúng ta có thể làm PCA trên toàn bộ dữ liệu để tìm ra các thành phần chính của dữ liệu, từ đó suy ra không gian con mà các điểm bình thường nằm gần. Việc xác định một điểm là bình thường hay bất thường được xác định bằng cách đo khoảng cách từ điểm đó tới không gian con tìm được. <FigRef figs="21.8">Hình 21.8</FigRef> minh hoạ cho việc xác định các sự kiện bất thường bằng PCA.

<figure id="fig-21-8">
  <img src="/figures/ch21/fig-21-8.jpg" alt="Hình 21.8 PCA xác định sự kiện bất thường">
  <figcaption><strong>Hình 21.8:</strong> PCA cho việc xác định các sự kiện <em>bất thường</em>. Giả sử rằng các sự kiện <em>bình thường</em> chiếm đa số và nằm gần trong một không gian con nào đó. Khi đó, nếu làm PCA trên toàn bộ dữ liệu, không gian con thu được gần với không gian con của tập các sự kiện <em>bình thường</em>. Lúc này, các điểm quá xa không gian con này, trong trường hợp này là các điểm màu cam, có thể được coi là các sự kiện <em>bất thường</em>.</figcaption>
</figure>

## 21.7 Thảo luận {#thao-luan}

- PCA là một phương pháp giảm chiều dữ liệu dựa trên việc tối đa lượng thông tin được giữ lại. Lượng thông tin được giữ lại được đo bằng tổng các phương sai trên mỗi thành phần của dữ liệu. Lượng dữ liệu sẽ được giữ lại nhiều nhất khi các chiều dữ liệu còn lại tương ứng với các vector riêng của các trị riêng lớn nhất của ma trận hiệp phương sai.
- Với các bài toán large-scale, đôi khi việc tính toán trên toàn bộ dữ liệu là không khả thi vì còn có vấn đề về bộ nhớ. Giải pháp là thực hiện PCA lần đầu trên một tập con dữ liệu vừa với bộ nhớ, sau đó lấy một tập con khác để *từ từ* (*incrementally*) cập nhật nghiệm của PCA tới khi nào hội tụ. Ý tưởng này khá giống với mini-batch Gradient Descent, và được gọi là Incremental PCA [ZYK06].
- Ngoài ra, còn rất nhiều hướng mở rộng của PCA, bạn đọc có thể tìm kiếm theo từ khoá: Sparse PCA [dGJL05], Kernel PCA [MSS⁺99], Robust PCA [CLMW11].

[^1]: Tổng các trị riêng của một ma trận vuông bất kỳ luôn bằng trace của ma trận đó.
[^2]: Mỗi thành phần trên đường chéo chính của ma trận hiệp phương sai chính là phương sai của thành phần dữ liệu tương ứng.
[^3]: Xin được bỏ qua phần chứng minh. Bạn đọc có thể xem Exercise 12.1 trong tài liệu tham khảo [Bis06] với lời giải tại <https://goo.gl/sM32pB>.
[^4]: Từ *riêng* trong trường hợp này không thực sự truyền tải thông tin. Từ *chính* được dùng vì nó đi kèm với văn cảnh của *phân tích thành phần chính*.
