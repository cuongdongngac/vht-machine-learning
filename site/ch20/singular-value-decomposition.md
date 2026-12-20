---
title: "Chương 20: Singular value decomposition"
description: "Chương 20: Singular value decomposition — eigen decomposition, compact SVD, truncated SVD, image compression."
---

# Chương 20: Singular value decomposition

## 20.1 Giới thiệu {#gioi-thieu}

Nhắc lại bài toán chéo hoá ma trận: Một ma trận vuông $\mathbf{A} \in \mathbb{R}^{n \times n}$ được gọi là *chéo hoá được* (*diagonalizable*) nếu tồn tại ma trận đường chéo $\mathbf{D}$ và ma trận khả nghịch $\mathbf{P}$ sao cho:

$$\mathbf{A} = \mathbf{PDP}^{-1} \tag{20.1}$$

Số lượng phần tử khác 0 của ma trận đường chéo $\mathbf{D}$ chính là rank của ma trận $\mathbf{A}$.

Nhân cả hai vế của (20.1) với $\mathbf{P}$ ta có:

$$\mathbf{AP} = \mathbf{PD} \tag{20.2}$$

Gọi $\mathbf{p}_i, \mathbf{d}_i$ lần lượt là cột thứ $i$ của ma trận $\mathbf{P}$ và $\mathbf{D}$. Vì mỗi một cột của vế trái và vế phải của (20.2) phải bằng nhau, ta cần có

$$\mathbf{Ap}_i = \mathbf{Pd}_i = d_{ii}\mathbf{p}_i \tag{20.3}$$

với $d_{ii}$ là phần tử thứ $i$ của $\mathbf{d}_i$. Dấu bằng thứ hai xảy ra vì $\mathbf{D}$ là ma trận đường chéo, tức $\mathbf{d}_i$ chỉ có thành phần $d_{ii}$ là khác 0. Biểu thức (20.3) chỉ ra rằng mỗi phần tử $d_{ii}$ phải là một trị riêng của $\mathbf{A}$ và mỗi vector cột $\mathbf{p}_i$ phải là một vector riêng của $\mathbf{A}$ ứng với trị riêng $d_{ii}$.

Cách phân tích một ma trận vuông thành nhân tử như (20.1) còn được gọi là *Eigen Decomposition*. Một điểm quan trọng là cách phân tích này chỉ được áp dụng với ma trận vuông và không phải lúc nào cũng tồn tại. Nó chỉ tồn tại nếu ma trận $\mathbf{A}$ có $n$ vector riêng độc lập tuyến tính, vì nếu không thì không tồn tại ma trận $\mathbf{P}$ khả nghịch. Thêm nữa, cách phân tích này cũng không phải là duy nhất vì nếu $\mathbf{P}, \mathbf{D}$ thoả mãn (20.1) thì $k\mathbf{P}, \mathbf{D}$ cũng thoả mãn với $k$ là một số thực khác 0 bất kỳ.

Việc phân tích một ma trận ra thành tích của nhiều ma trận đặc biệt khác (*matrix factorization* hoặc *matrix decomposition*) mang lại nhiều ích lợi quan trọng mà các bạn sẽ thấy: giảm số chiều dữ liệu, nén dữ liệu, tìm hiểu các đặc tính của dữ liệu, giải các hệ phương trình tuyến tính, clustering, và nhiều ứng dụng khác. Hệ thống khuyến nghị cũng là một trong rất nhiều ứng dụng của matrix factorization.

Trong chương này, chúng ta sẽ làm quen với một trong những phương pháp matrix factorization rất đẹp của đại số tuyến tính có tên là *singular value decomposition* (SVD) [GR70].

Các bạn sẽ thấy, mọi ma trận, không nhất thiết là vuông, đều có thể được phân tích thành tích của ba ma trận đặc biệt.

## 20.2 Singular value decomposition {#singular-value-decomposition}

Để hạn chế nhầm lẫn trong các phép toán nhân ma trận, chúng ta cần để ý tới kích thước của mỗi ma trận. Trong chương này, ta sẽ ký hiệu một ma trận cùng với số chiều của nó, ví dụ $\mathbf{A}_{m \times n}$ dùng để ký hiệu một ma trận $\mathbf{A} \in \mathbb{R}^{m \times n}$.

### 20.2.1 Phát biểu SVD

<CalloutBox type="definition" title="Singular value decomposition">

*Một ma trận* $\mathbf{A}_{m \times n}$ *bất kỳ đều có thể phân tích thành dạng:*

$$\mathbf{A}_{m \times n} = \mathbf{U}_{m \times m}\mathbf{\Sigma}_{m \times n}(\mathbf{V}_{n \times n})^T \tag{20.4}$$

*Trong đó,* $\mathbf{U}, \mathbf{V}$ *là các ma trận trực giao,* $\mathbf{\Sigma}$ *là một ma trận đường chéo cùng kích thước với* $\mathbf{A}$. *Các phần tử trên đường chéo chính của* $\mathbf{\Sigma}$ *là không âm và được theo thứ tự giảm dần* $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0 = 0 = \dots = 0$. *Số lượng các phần tử khác 0 trong* $\mathbf{\Sigma}$ *chính là rank của ma trận* $\mathbf{A}$: $r = \mathit{rank}(\mathbf{A})$.

</CalloutBox>

SVD của một ma trận bất kỳ luôn tồn tại. Bạn đọc có thể tìm thấy chứng minh cho việc này tại <https://goo.gl/TdtWDQ>. Cách biểu diễn (20.4) không là duy nhất vì ta chỉ cần đổi dấu của cả $\mathbf{U}$ và $\mathbf{V}$ thì (20.4) vẫn thoả mãn.

<FigRef figs="20.1">Hình 20.1</FigRef> mô tả SVD của ma trận $\mathbf{A}_{m \times n}$ trong hai trường hợp: $m < n$ và $m > n$. Trường hợp $m = n$ có thể xếp vào một trong hai trường hợp trên.

<figure id="fig-20-1">
  <img src="/figures/ch20/fig-20-1.jpg" alt="Hình 20.1 SVD cho ma trận A">
  <figcaption><strong>Hình 20.1:</strong> SVD cho ma trận <strong>A</strong> khi: <em>m</em> &lt; <em>n</em> (hình trên), và <em>m</em> &gt; <em>n</em> (hình dưới). <strong>Σ</strong> là một ma trận đường chéo với các phần tử trên đó giảm dần và không âm. Màu đỏ càng đậm thể hiện giá trị càng cao. Các ô màu trắng trên ma trận này thể hiện giá trị 0.</figcaption>
</figure>

### 20.2.2 Nguồn gốc tên gọi singular value decomposition

Tạm bỏ qua chiều của mỗi ma trận, từ (20.4) ta có:

$$\mathbf{AA}^T = \mathbf{U\Sigma V}^T(\mathbf{U\Sigma V}^T)^T \tag{20.5}$$

$$= \mathbf{U\Sigma V}^T\mathbf{V\Sigma}^T\mathbf{U}^T \tag{20.6}$$

$$= \mathbf{U\Sigma\Sigma}^T\mathbf{U}^T = \mathbf{U\Sigma\Sigma}^T\mathbf{U}^{-1} \tag{20.7}$$

Dấu bằng ở (20.6) xảy ra vì $\mathbf{V}^T\mathbf{V} = \mathbf{I}$ do $\mathbf{V}$ là một ma trận trực giao. Dấu bằng ở (20.7) xảy ra vì $\mathbf{U}$ là một ma trận trực giao.

Quan sát thấy rằng $\mathbf{\Sigma\Sigma}^T$ là một ma trận đường chéo với các phần tử trên đường chéo là $\sigma^2_1, \sigma^2_2, \dots$. Vậy (20.7) chính là một eigen decomposition của $\mathbf{AA}^T$. Thêm nữa, $\sigma^2_1, \sigma^2_2, \dots$ chính là các trị riêng của $\mathbf{AA}^T$. Ma trận $\mathbf{AA}^T$ luôn là ma trận nửa xác định dương nên các trị riêng của nó là không âm. Các $\sigma_i$, là căn bậc hai của các trị riêng của $\mathbf{AA}^T$, còn được gọi là *singular value* của $\mathbf{A}$. Tên gọi *singular value decomposition* xuất phát từ đây.

Cũng theo đó, mỗi cột của $\mathbf{U}$ chính là một vector riêng của $\mathbf{AA}^T$. Ta gọi mỗi cột này là một *left-singular vector* của $\mathbf{A}$. Tương tự như thế, $\mathbf{A}^T\mathbf{A} = \mathbf{V\Sigma}^T\mathbf{\Sigma V}^T$ và các cột của $\mathbf{V}$ còn được gọi là các *right-singular vectors* của $\mathbf{A}$.

Trong Python, để tính SVD của một ma trận, chúng ta sử dụng module `linalg` của `numpy`:

```python
from __future__ import print_function
import numpy as np
from numpy import linalg as LA

m, n = 3, 4
A = np.random.rand(m, n)
U, S, V = LA.svd(A) # A = U*S*V (no V transpose here)
# checking if U, V are orthogonal and S is a diagonal matrix with
# nonnegative decreasing elements
print('Frobenius norm of (UU^T - I) =', LA.norm(U.dot(U.T) - np.eye(m)))
print('S = ', S)
print('Frobenius norm of (VV^T - I) =', LA.norm(V.dot(V.T) - np.eye(n)))
```

Kết quả:

```text
Frobenius norm of (UU^T - I) = 4.09460889695e-16
S =  [ 1.76321041  0.59018069  0.3878011 ]
Frobenius norm of (VV^T - I) = 5.00370755311e-16
```

Lưu ý rằng biến `S` được trả về chỉ bao gồm các phần tử trên đường chéo của $\mathbf{\Sigma}$. Biến `V` trả về là $\mathbf{V}^T$ trong (20.4).

### 20.2.3 Singular value của một ma trận nửa xác định dương

Giả sử $\mathbf{A}$ là một ma trận đối xứng vuông nửa xác định dương, ta sẽ chứng minh rằng các singular value của $\mathbf{A}$ chính là các trị riêng của nó. Thật vậy, gọi $\lambda$ là một trị riêng của $\mathbf{A}$ và $\mathbf{x}$ là một vector riêng ứng với trị riêng đó, hơn nữa $\|\mathbf{x}\|_2 = 1$. Vì $\mathbf{A}$ là nửa xác định dương, ta phải có $\lambda \ge 0$. Ta có

$$\mathbf{Ax} = \lambda\mathbf{x} \Rightarrow \mathbf{A}^T\mathbf{Ax} = \lambda\mathbf{Ax} = \lambda^2\mathbf{x} \tag{20.8}$$

Như vậy, $\lambda^2$ là một trị riêng của $\mathbf{A}^T\mathbf{A}$ $\Rightarrow$ singular value của $\mathbf{A}$ chính là $\sqrt{\lambda^2} = \lambda$.

### 20.2.4 Compact SVD

Viết lại biểu thức (20.4) dưới dạng tổng của các ma trận có rank bằng 1:

$$\mathbf{A} = \sigma_1\mathbf{u}_1\mathbf{v}_1^T + \sigma_2\mathbf{u}_2\mathbf{v}_2^T + \dots + \sigma_r\mathbf{u}_r\mathbf{v}_r^T \tag{20.9}$$

với chú ý rằng mỗi $\mathbf{u}_i\mathbf{v}_i^T, 1 \le i \le r,$ là một ma trận có rank bằng 1.

Rõ ràng trong cách biểu diễn này, ma trận $\mathbf{A}$ chỉ phụ thuộc vào $r$ cột đầu tiên của $\mathbf{U}, \mathbf{V}$ và $r$ giá trị khác 0 trên đường chéo của ma trận $\mathbf{\Sigma}$. Vì vậy ta có một cách phân tích *gọn* hơn và gọi là *compact SVD*:

$$\mathbf{A} = \mathbf{U}_r\mathbf{\Sigma}_r(\mathbf{V}_r)^T \tag{20.10}$$

với $\mathbf{U}_r, \mathbf{V}_r$ lần lượt là ma trận được tạo bởi $r$ cột đầu tiên của $\mathbf{U}$ và $\mathbf{V}$. $\mathbf{\Sigma}_r$ là ma trận con được tạo bởi $r$ hàng đầu tiên và $r$ cột đầu tiên của $\mathbf{\Sigma}$. Nếu ma trận $\mathbf{A}$ có rank nhỏ hơn rất nhiều so với số hàng và số cột $r \ll m, n$, ta sẽ được lợi nhiều về việc lưu trữ.

Dưới đây là ví dụ minh hoạ với $m = 4, n = 6, r = 2$.

<figure id="fig-20-2">
  <img src="/figures/ch20/fig-20-2.jpg" alt="Hình 20.2 Biểu diễn SVD dạng thu gọn">
  <figcaption><strong>Hình 20.2:</strong> Biểu diễn SVD dạng thu gọn và biểu diễn ma trận dưới dạng tổng các ma trận có rank bằng 1. Các khối ma trận đặt cạnh nhau thể hiện phép nhân ma trận.</figcaption>
</figure>

### 20.2.5 Truncated SVD

Nhắc lại rằng trong ma trận $\mathbf{\Sigma}$, các giá trị trên đường chéo là không âm và giảm dần $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0 = 0 = \dots = 0$. Thông thường, chỉ một lượng nhỏ các $\sigma_i$ mang giá trị lớn, các giá trị còn lại thường nhỏ và gần 0. Khi đó ta có thể xấp xỉ ma trận $\mathbf{A}$ bằng tổng của $k < r$ ma trận có rank 1:

$$\mathbf{A} \approx \mathbf{A}_k = \mathbf{U}_k\mathbf{\Sigma}_k(\mathbf{V}_k)^T = \sigma_1\mathbf{u}_1\mathbf{v}_1^T + \sigma_2\mathbf{u}_2\mathbf{v}_2^T + \dots + \sigma_k\mathbf{u}_k\mathbf{v}_k^T \tag{20.11}$$

Dưới đây là một định lý thú vị. Định lý này nói rằng sai số do cách xấp xỉ trên chính là căn bậc hai của tổng bình phương của các singular value mà ta đã bỏ qua ở phần cuối của $\mathbf{\Sigma}$. Ở đây sai số được định nghĩa là Frobenius norm của hiệu hai ma trận.

<CalloutBox type="theorem" title="Định lý 20.1: Sai số do xấp xỉ bởi truncated SVD">

Nếu xấp xỉ một ma trận $\mathbf{A}$ có rank $r$ bởi truncated SVD với $k < r$ phần tử, sai số do cách xấp xỉ này là

$$\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i=k+1}^{r} \sigma_i^2 \tag{20.12}$$

</CalloutBox>

**Chứng minh:** Sử dụng tính chất $\|\mathbf{X}\|_F^2 = \text{trace}(\mathbf{XX}^T)$ và $\text{trace}(\mathbf{XY}) = \text{trace}(\mathbf{YX})$ với mọi ma trận $\mathbf{X}, \mathbf{Y}$ ta có

$$\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \left\|\sum_{i=k+1}^{r} \sigma_i\mathbf{u}_i\mathbf{v}_i^T\right\|_F^2 = \text{trace}\left\{\left(\sum_{i=k+1}^{r} \sigma_i\mathbf{u}_i\mathbf{v}_i^T\right)\left(\sum_{j=k+1}^{r} \sigma_j\mathbf{u}_j\mathbf{v}_j^T\right)^T\right\} \tag{20.13}$$

$$= \text{trace}\left\{\sum_{i=k+1}^{r} \sum_{j=k+1}^{r} \sigma_i\sigma_j\mathbf{u}_i\mathbf{v}_i^T\mathbf{v}_j\mathbf{u}_j^T\right\} = \text{trace}\left\{\sum_{i=k+1}^{r} \sigma_i^2\mathbf{u}_i\mathbf{u}_i^T\right\} \tag{20.14}$$

$$= \text{trace}\left\{\sum_{i=k+1}^{r} \sigma_i^2\mathbf{u}_i^T\mathbf{u}_i\right\} \tag{20.15}$$

$$= \text{trace}\left\{\sum_{i=k+1}^{r} \sigma_i^2\right\} = \sum_{i=k+1}^{r} \sigma_i^2 \tag{20.16}$$

Dấu bằng thứ hai ở (20.14) xảy ra vì $\mathbf{V}$ có các cột vuông góc với nhau. Dấu bằng ở (20.15) xảy ra vì hàm trace có tính chất giao hoán. Dấu bằng ở (20.16) xảy ra vì biểu thức trong dấu ngoặc là một số vô hướng. <span class="qed">$\square$</span>

Thay $k = 0$ ta sẽ có

$$\|\mathbf{A}\|_F^2 = \sum_{i=1}^{r} \sigma_i^2 \tag{20.17}$$

Từ đó

$$\frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2} = \frac{\sum_{i=k+1}^{r} \sigma_i^2}{\sum_{j=1}^{r} \sigma_j^2} \tag{20.18}$$

Như vậy, **sai số do xấp xỉ càng nhỏ nếu các singular value bị *truncated* có giá trị càng nhỏ so với các singular value được giữ lại.** Đây là một định lý quan trọng giúp xác định việc xấp xỉ ma trận dựa trên lượng thông tin muốn giữ lại. Với giả sử rằng *lượng thông tin* được định nghĩa là tổng bình phương của các singular value. Ví dụ, nếu ta muốn giữ lại ít nhất 90% lượng thông tin trong $\mathbf{A}$, trước hết ta tính $\sum_{j=1}^{r} \sigma_j^2$, sau đó chọn $k$ là số nhỏ nhất sao cho

$$\frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{j=1}^{r} \sigma_j^2} \ge 0.9 \tag{20.19}$$

Khi $k$ nhỏ, ma trận $\mathbf{A}_k$ có rank là $k$, là một ma trận có rank nhỏ. Vì vậy, Truncated SVD còn được coi là một phương pháp *low-rank approximation*.

### 20.2.6 Xấp xỉ rank $k$ tốt nhất

Người ta chứng minh được rằng[^1] $\mathbf{A}_k$ chính là nghiệm của bài toán tối ưu sau đây:

$$\min_{\mathbf{B}} \|\mathbf{A} - \mathbf{B}\|_F \tag{20.20}$$

thoả mãn: $\text{rank}(\mathbf{B}) = k$

và như đã chứng minh ở trên $\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i=k+1}^{r} \sigma_i^2$.

Nếu sử dụng $\ell_2$ norm của ma trận (xem Phụ lục A) thay vì Frobenius norm để đo sai số, $\mathbf{A}_k$ cũng là nghiệm của bài toán tối ưu

$$\min_{\mathbf{B}} \|\mathbf{A} - \mathbf{B}\|_2 \tag{20.21}$$

thoả mãn: $\text{rank}(\mathbf{B}) = k$

và sai số $\|\mathbf{A} - \mathbf{A}_k\|_2^2 = \sigma_{k+1}^2$. Trong đó, norm 2 của một ma trận được định nghĩa bởi

$$\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|_2=1} \|\mathbf{Ax}\|_2 \tag{20.22}$$

Frobenius norm và $\ell_2$ norm là hai norm được sử dụng nhiều nhất trong ma trận. Như vậy, xét trên cả hai norm này, truncated SVD đều cho xấp xỉ tốt nhất. Vì vậy, truncated SVD còn được coi là *xấp xỉ rank thấp tốt nhất* (*best low-rank approximation*).

## 20.3 SVD cho image compression {#svd-image-compression}

<figure id="fig-20-3">
  <img src="/figures/ch20/fig-20-3.jpg" alt="Hình 20.3 Ví dụ về SVD cho ảnh">
  <figcaption><strong>Hình 20.3:</strong> Ví dụ về SVD cho ảnh. (a) Bức ảnh gốc là một ảnh xám, là một ma trận cỡ 960 × 1440. (b) Giá trị của các singular values của ma trận ảnh theo logscale. Có thể thấy rằng các singular value giảm nhanh ở khoảng <em>k</em> = 200. (c) Biểu diễn lượng thông tin được giữ lại khi chọn các <em>k</em> khác nhau. Có thể nhận thấy từ khoảng <em>k</em> = 200, lượng thông tin giữ lại là gần bằng 1. Vậy ta có thể xấp xỉ ma trận ảnh này bằng một ma trận có rank nhỏ hơn. (d), (e), (f) Các ảnh xấp xỉ với <em>k</em> lần lượt là 5, 50, 100.</figcaption>
</figure>

Xét ví dụ trong <FigRef figs="20.3">Hình 20.3</FigRef>. Bức ảnh gốc trong <FigRef figs="20.3">Hình 20.3a</FigRef> là một ảnh xám có kích thước 960 × 1440 pixel. Bức ảnh này có thể được coi là một ma trận $\mathbf{A} \in \mathbb{R}^{960 \times 1440}$. Ta có thể quan sát thấy rằng ma trận này là *low-rank* vì rất nhiều *tầng* của tòa nhà nhìn tương tự nhau. <FigRef figs="20.3">Hình 20.3b</FigRef> là giá trị của các singular value của bức ảnh được sắp xếp theo thứ tự giảm dần. Chú ý rằng giá trị của các singular value được biểu diễn trên thang log10 nên các giá trị singular đầu tiên rất lớn so với các giá trị singular ở cuối. <FigRef figs="20.3">Hình 20.3c</FigRef> mô tả chất lượng của việc xấp xỉ $\mathbf{A}$ bằng $\mathbf{A}_k$ bằng truncated SVD. Ta cũng thấy rằng giá trị này xấp xỉ bằng 1 tại $k = 200$. <FigRef figs="20.3">Hình 20.3d</FigRef>, <FigRef figs="20.3">Hình 20.3e</FigRef>, <FigRef figs="20.3">Hình 20.3f</FigRef> là các bức ảnh xấp xỉ khi chọn các giá trị $k$ khác nhau. Khi $k$ gần 100, lượng thông tin mất đi rơi vào khoảng nhỏ hơn 3%, ảnh thu được có chất lượng gần như ảnh gốc.

Để lưu ảnh với truncated SVD, ta sẽ lưu các ma trận $\mathbf{U}_k \in \mathbb{R}^{m \times k}, \mathbf{\Sigma}_k \in \mathbb{R}^{k \times k}, \mathbf{V}_k \in \mathbb{R}^{n \times k}$. Tổng số phần tử phải lưu là $k(m + n + 1)$ với chú ý rằng ta chỉ cần lưu các giá trị trên đường chéo của $\mathbf{\Sigma}_k$. Giả sử mỗi phần tử được lưu bởi một số thực bốn byte, thế thì số byte cần lưu trữ là $4k(m + n + 1)$. Nếu so giá trị này với ảnh gốc có kích thước $mn$, mỗi giá trị là một số nguyên một byte, tỉ lệ nén là

$$\frac{4k(m+n+1)}{mn} \tag{20.23}$$

Khi $k \ll m, n$, ta được một tỉ lệ nhỏ hơn 1. Trong ví dụ trên, $m = 960, n = 1440, k = 100$, tỉ lệ nén là xấp xỉ 0.69, tức đã tiết kiệm được khoảng 30% bộ nhớ.

## 20.4 Thảo luận {#thao-luan}

- Ngoài ứng dụng nêu trên, SVD còn được ứng dụng trong việc giải phương trình tuyến tính thông qua giả nghịch đảo Moore Penrose (<https://goo.gl/4wrXue>), recommendation system [SKKR00], dimensionality reduction [Cyb89], image deblurring [HNO06], clustering [DFK⁺04], v.v..
- Khi ma trận $\mathbf{A}$ lớn, việc tính toán SVD của nó tốn nhiều thời gian. Cách tính Truncated SVD với $k$ nhỏ bằng cách tính SVD như được sử dụng trở nên không khả thi. Thay vào đó, có một phương pháp lặp giúp tính các trị riêng và vector riêng của một ma trận lớn một cách hiệu quả, và ta chỉ cần tìm $k$ trị riêng lớn nhất của ma trận $\mathbf{AA}^T$ và các vector riêng tương ứng, việc này sẽ tiết kiệm được khá nhiều thời gian. Bạn đọc có thể tìm đọc thêm *Power method for approximating eigenvalues* (<https://goo.gl/PfDqsn>).
- Source code trong chương này có thể được tìm thấy tại <https://goo.gl/Z3wbsU>.

### Đọc thêm

1. *Singular Value Decomposition - Stanford University* (<https://goo.gl/Gp726X>).
2. *Singular Value Decomposition - Princeton* (<https://goo.gl/HKpcsB>).
3. *CS168: The Modern Algorithmic Toolbox Lecture #9: The Singular Value Decomposition (SVD) and Low-Rank Matrix Approximations - Stanford* (<https://goo.gl/RV57KU>).
4. *The Moore-Penrose Pseudoinverse (Math 33A - UCLA)* (<https://goo.gl/VxMYx1>).

[^1]: Singular Value Decomposition – Princeton (<https://goo.gl/hU38GF>).
