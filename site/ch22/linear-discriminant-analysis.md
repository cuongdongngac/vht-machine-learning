---
title: "Chương 22: Linear discriminant analysis"
description: "Chương 22: Linear discriminant analysis — LDA nhị phân và nhiều lớp, Fisher discriminant, ví dụ Python."
---

# Chương 22: Linear discriminant analysis

## 22.1 Giới thiệu {#gioi-thieu}

Trong chương trước, chúng ta đã làm quen với một thuật toán giảm chiều dữ liệu phổ biến nhất – principal component analysis (PCA).

Như đã đề cập, PCA là một mô hình unsupervised learning, tức là nó chỉ sử dụng các vector mô tả dữ liệu mà không cần tới nhãn, nếu có, của dữ liệu. Tuy nhiên, trong bài toán phân lớp, việc khai thác mối liên quan giữa dữ liệu và nhãn sẽ mang lại kết quả phân loại tốt hơn.

Nhắc lại rằng PCA là phương pháp giảm chiều dữ liệu sao cho lượng thông tin về dữ liệu, thể hiện ở tổng phương sai của các thành phần được giữ lại, được giữ lại là nhiều nhất. Tuy nhiên, trong nhiều bài toán, ta không cần giữ lại lượng thông tin lớn nhất mà chỉ cần giữ lại thông tin cần thiết cho riêng bài toán đó. Xét ví dụ về bài toán phân lớp nhị phân được mô tả trong <FigRef figs="22.1">Hình 22.1</FigRef>. Ở đây, ta giả sử rằng dữ liệu được chiếu lên một đường thẳng và mỗi điểm được thay bởi hình chiếu của nó lên đường thẳng kia. Như vậy, số chiều dữ liệu đã được giảm từ hai về một. Câu hỏi đặt ra là, đường thẳng cần có phương như thế nào để hình chiếu của dữ liệu trên đường thẳng này *giúp ích cho việc phân lớp nhất*? Việc phân lớp đơn giản nhất có thể được hiểu là việc tìm ra một ngưỡng giúp phân tách hai lớp một cách đơn giản và đạt kết quả tốt nhất. Xét hai đường thẳng $d_1$ và $d_2$. Trong đó phương của $d_1$ gần với phương của thành phần chính nếu thực hiện PCA, phương của $d_2$ gần với phương của thành phần phụ tìm được bằng PCA. Nếu ta làm giảm chiều dữ liệu bằng PCA, ta sẽ thu được dữ liệu gần với các điểm được chiếu lên $d_1$. Lúc này việc phân tách hai lớp trở nên phức tạp vì các điểm dữ liệu mới của hai lớp chồng lấn lên nhau. Ngược lại, nếu ta chiếu dữ liệu lên đường thẳng gần với thành phần phụ tìm được bởi PCA, tức $d_2$, các điểm hình chiếu nằm hoàn toàn về hai phía khác nhau của điểm màu lục trên đường thẳng này. Với bài toán phân lớp, việc chiếu dữ liệu lên $d_2$ vì vậy sẽ mang lại hiệu quả hơn. Việc phân loại một điểm dữ liệu mới sẽ được xác định nhanh chóng bằng cách so sánh hình chiếu của nó lên $d_2$ với điểm màu xanh lục này.

<figure id="fig-22-1">
  <img src="/figures/ch22/fig-22-1.jpg" alt="Hình 22.1 Chiếu dữ liệu lên các đường thẳng">
  <figcaption><strong>Hình 22.1:</strong> Chiếu dữ liệu lên các đường thẳng khác nhau. Có hai lớp dữ liệu minh hoạ bởi các điểm màu xanh và đỏ trong không gian hai chiều. Số chiều được giảm về một bằng cách chiếu dữ liệu lên các đường thẳng khác nhau <em>d</em><sub>1</sub> và <em>d</em><sub>2</sub>. Trong hai cách chiếu này, phương của <em>d</em><sub>1</sub> gần giống với phương của thành phần chính thứ nhất của dữ liệu, phương của <em>d</em><sub>2</sub> gần với thành phần phụ của dữ liệu nếu dùng PCA. Khi chiếu dữ liệu lên <em>d</em><sub>1</sub>, nhiều điểm màu đỏ và xanh bị chồng lấn lên nhau, khiến cho việc phân loại dữ liệu là không khả thi trên đường thẳng này. Ngược lại, khi được chiếu lên <em>d</em><sub>2</sub>, dữ liệu của hai lớp được chia thành các cụm tương ứng tách biệt nhau, khiến cho việc phân lớp trở nên đơn giản hơn và hiệu quả hơn. Các đường cong hình chuông thể hiện xấp xỉ phân bố xác suất của dữ liệu hình chiếu trong mỗi lớp.</figcaption>
</figure>

Qua ví dụ trên ta thấy rằng, **không phải trong mọi trường hợp việc giữ lại thông tin nhiều nhất sẽ luôn mang lại kết quả tốt nhất.** Chú ý rằng kết quả của phân tích trên đây không có nghĩa là thành phần phụ mang lại hiệu quả tốt hơn thành phần chính. Việc chiếu dữ liệu lên đường thẳng nào giúp ích cho các bài toán phân lớp cần nhiều phân tích cụ thể hơn nữa. Ngoài ra, hai đường thẳng $d_1$ và $d_2$ trên đây không vuông góc với nhau, chúng được chọn gần với các thành phần chính và phụ của dữ liệu phục vụ cho mục đích minh hoạ.

Linear discriminant analysis (LDA) được ra đời nhằm tìm ra phương chiếu dữ liệu hiệu quả cho bài toán phân lớp. LDA có thể được coi là một phương pháp giảm chiều dữ liệu, cũng có thể được coi là một phương pháp phân lớp, và cũng có thể được áp dụng đồng thời cho cả hai, tức giảm chiều dữ liệu sao cho việc phân lớp hiệu quả nhất. Số chiều của dữ liệu mới là nhỏ hơn hoặc bằng $C - 1$ trong đó $C$ là số lượng lớp dữ liệu. Từ *discriminant* được hiểu là *những thông tin đặc trưng cho mỗi lớp, khiến nó không bị lẫn với các classes khác*. Từ *linear* được dùng vì cách giảm chiều dữ liệu được thực hiện dựa trên một ma trận chiếu – là một phép biến đổi tuyến tính.

Trong Mục 22.2 dưới đây, chúng ta sẽ thảo luận về LDA cho bài toán phân lớp nhị phân. Mục 22.3 sẽ tổng quát LDA lên cho trường hợp với nhiều lớp dữ liệu. Mục 22.4 sẽ có các ví dụ và code Python cho LDA.

## 22.2 LDA cho bài toán phân lớp nhị phân {#lda-nhi-phan}

<figure id="fig-22-2">
  <img src="/figures/ch22/fig-22-2.jpg" alt="Hình 22.2 Kỳ vọng và phương sai ảnh hưởng độ discriminant">
  <figcaption><strong>Hình 22.2:</strong> Khoảng cách giữa các kỳ vọng và tổng các phương sai ảnh hưởng tới độ <em>discriminant</em> của dữ liệu. (a) Khoảng cách giữa hai kỳ vọng là lớn nhưng phương sai trong mỗi class cũng lớn, khiến cho hai phân phối chồng lấn lên nhau (phần màu xám). (b) Phương sai cho mỗi class là rất nhỏ nhưng hai kỳ vọng quá gần nhau, khiến khó phân biệt hai class. (c) Khi phương sai đủ nhỏ và khoảng cách giữa hai kỳ vọng đủ lớn, ta thấy rằng dữ liệu <em>discriminative</em> hơn.</figcaption>
</figure>

### 22.2.1 Ý tưởng cơ bản

Quay lại với <FigRef figs="22.1">Hình 22.1</FigRef>, giả sử rằng dữ liệu của mỗi lớp khi được chiếu xuống một đường thẳng tuân theo phân phối chuẩn, có hàm mật độ xác suất là một đường hình chuông. Độ rộng của mỗi đường hình chuông này thể hiện *độ lệch chuẩn* (*standard deviation*[^1], ký hiệu là $s$) của dữ liệu.

Dữ liệu càng tập trung thì độ lệch chuẩn càng nhỏ, càng phân tán thì độ lệch chuẩn càng cao. Khi được chiếu lên $d_1$, dữ liệu của hai lớp bị phân tán quá nhiều, khiến cho chúng bị trộn lẫn vào nhau. Khi được chiếu lên $d_2$, mỗi lớp đều có độ lệch chuẩn nhỏ, khiến cho dữ liệu trong từng lớp tập trung hơn, dẫn đến kết quả tốt hơn.

Tuy nhiên, việc độ lệch chuẩn nhỏ trong mỗi lớp chưa đủ để đảm bảo độ *discriminant* của dữ liệu là tốt hơn. Xét các ví dụ trong <FigRef figs="22.2">Hình 22.2</FigRef>. <FigRef figs="22.2">Hình 22.2a</FigRef> chính là trường hợp trong <FigRef figs="22.1">Hình 22.1</FigRef> khi dữ liệu được chiếu lên $d_1$. Cả hai lớp đều quá phân tán khiến cho lượng chồng lấn (phần diện tích màu xám) là lớn, tức dữ liệu chưa thực sự *discriminative*. <FigRef figs="22.2">Hình 22.2b</FigRef> là trường hợp khi độ lệch chuẩn của hai lớp đều nhỏ, tức dữ liệu trong mỗi lớp tập trung hơn. Tuy nhiên, vấn đề với trường hợp này là khoảng cách giữa hai lớp, được đo bằng khoảng cách giữa hai kỳ vọng $m_1$ và $m_2$, là quá nhỏ, khiến cho phần chồng lấn cũng chiếm một tỉ lệ lớn, và tất nhiên, cũng không tốt cho việc phân lớp. <FigRef figs="22.2">Hình 22.2c</FigRef> là trường hợp khi cả hai độ lệch chuẩn là nhỏ và khoảng cách giữa hai kỳ vọng là lớn, phần chồng lấn nhỏ không đáng kể.

Vậy, độ lệch chuẩn và khoảng cách giữa hai kỳ vọng cụ thể đại diện cho các tiêu chí gì?

- Độ lệch chuẩn nhỏ thể hiện việc dữ liệu ít phân tán, tức dữ liệu trong mỗi lớp có xu hướng giống nhau. Hai phương sai $s_1^2, s_2^2$ còn được gọi là các **within-class variance**.
- Khoảng cách giữa các kỳ vọng là lớn chứng tỏ rằng hai lớp nằm xa nhau, tức dữ liệu giữa các lớp là khác nhau nhiều. Bình phương khoảng cách giữa hai kỳ vọng $(m_1 - m_2)^2$ còn được gọi là **between-class variance**.

Hai lớp dữ liệu được gọi là *discriminative* nếu hai lớp đó cách xa nhau (between-class variance lớn) và dữ liệu trong mỗi lớp có xu hướng giống nhau (within-class variance nhỏ). LDA là thuật toán đi tìm một phép chiếu sao cho tỉ lệ giữa *between-class variance* và *within-class variance* lớn nhất có thể.

### 22.2.2 Hàm mục tiêu của LDA

Giả sử rằng có $N$ điểm dữ liệu $\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_N \in \mathbb{R}^D$ trong đó $N_1 < N$ điểm đầu tiên thuộc lớp thứ nhất, $N_2 = N - N_1$ điểm còn lại thuộc lớp thứ hai. Ký hiệu $\mathcal{C}_1 = \{n | 1 \le n \le N_1\}$ là tập hợp các chỉ số của các điểm thuộc lớp thứ nhất và $\mathcal{C}_2 = \{m | N_1 + 1 \le m \le N\}$ là tập hợp các chỉ số của các điểm thuộc lớp thứ hai.

Phép chiếu dữ liệu xuống một đường thẳng có thể được mô tả bằng một vector hệ số $\mathbf{w}$, giá trị tương ứng của mỗi điểm dữ liệu mới được cho bởi

$$z_n = \mathbf{w}^T\mathbf{x}_n, 1 \le n \le N \tag{22.1}$$

Vector kỳ vọng của mỗi lớp được tính bởi

$$\mathbf{m}_k = \frac{1}{N_k}\sum_{n \in \mathcal{C}_k} \mathbf{x}_n, k = 1, 2 \tag{22.2}$$

$$\Rightarrow m_1 - m_2 = \frac{1}{N_1}\sum_{i \in \mathcal{C}_1} z_i - \frac{1}{N_2}\sum_{j \in \mathcal{C}_2} z_j = \mathbf{w}^T(\mathbf{m}_1 - \mathbf{m}_2) \tag{22.3}$$

Các **within-class variance** được định nghĩa là

$$s_k^2 = \sum_{n \in \mathcal{C}_k} (z_n - m_k)^2, k = 1, 2 \tag{22.4}$$

*Chú ý rằng các within-class variance ở đây không được lấy trung bình như phương sai thông thường. Điều này được lý giải là tầm quan trọng của mỗi within-class variance nên tỉ lệ thuận với số lượng điểm dữ liệu trong lớp đó, tức within-class variance bằng phương sai nhân với số điểm trong lớp đó.*

LDA là thuật toán đi tìm giá trị lớn nhất của hàm mục tiêu

$$J(\mathbf{w}) = \frac{(m_1 - m_2)^2}{s_1^2 + s_2^2} \tag{22.5}$$

Thông qua việc tối đa hàm mục tiêu này, ta sẽ thu được *between-class variance* $(m_1 - m_2)^2$, lớn và *within-class variance*, $s_1^2 + s_2^2$ nhỏ.

Tiếp theo, chúng ta sẽ tìm biểu thức phụ thuộc giữa tử số và mẫu số trong vế phải của (22.5) vào $\mathbf{w}$. Với tử số,

$$(m_1 - m_2)^2 = (\mathbf{w}^T(\mathbf{m}_1 - \mathbf{m}_2))^2 = \mathbf{w}^T\underbrace{(\mathbf{m}_1 - \mathbf{m}_2)(\mathbf{m}_1 - \mathbf{m}_2)^T}_{\mathbf{S}_B}\mathbf{w} = \mathbf{w}^T\mathbf{S}_B\mathbf{w} \tag{22.6}$$

$\mathbf{S}_B$ còn được gọi là ma trận **between-class covariance**. Có thể nhận thấy đây là một ma trận đối xứng nửa xác định dương. Với mẫu số,

$$s_1^2 + s_2^2 = \sum_{k=1}^{2} \sum_{n \in \mathcal{C}_k} (\mathbf{w}^T(\mathbf{x}_n - \mathbf{m}_k))^2$$

$$= \mathbf{w}^T \underbrace{\sum_{k=1}^{2} \sum_{n \in \mathcal{C}_k} (\mathbf{x}_n - \mathbf{m}_k)(\mathbf{x}_n - \mathbf{m}_k)^T}_{\mathbf{S}_W} \mathbf{w} = \mathbf{w}^T\mathbf{S}_W\mathbf{w} \tag{22.7}$$

$\mathbf{S}_W$ còn được gọi là ma trận **within-class covariance**. Đây cũng là một ma trận đối xứng nửa xác định dương vì nó là tổng của hai ma trận đối xứng nửa xác định dương[^2].

Như vậy, bài toán tối ưu cho LDA trở thành

$$\mathbf{w} = \arg\max_{\mathbf{w}} \frac{\mathbf{w}^T\mathbf{S}_B\mathbf{w}}{\mathbf{w}^T\mathbf{S}_W\mathbf{w}} \tag{22.8}$$

### 22.2.3 Nghiệm của bài toán tối ưu

Nghiệm $\mathbf{w}$ của (22.8) sẽ là nghiệm của phương trình đạo hàm hàm mục tiêu bằng 0. Sử dụng quy tắc chuỗi cho đạo hàm hàm nhiều biến và công thức $\nabla_{\mathbf{w}}\mathbf{w}^T\mathbf{Aw} = 2\mathbf{Aw}$ nếu $\mathbf{A}$ là một ma trận đối xứng, ta thu được

$$\nabla_{\mathbf{w}}J(\mathbf{w}) = \frac{1}{(\mathbf{w}^T\mathbf{S}_W\mathbf{w})^2}(2\mathbf{S}_B\mathbf{w}(\mathbf{w}^T\mathbf{S}_W\mathbf{w}) - 2\mathbf{w}^T\mathbf{S}_B\mathbf{w}\mathbf{S}_W\mathbf{w}) = \mathbf{0} \tag{22.9}$$

$$\Leftrightarrow \mathbf{S}_B\mathbf{w} = \frac{\mathbf{w}^T\mathbf{S}_B\mathbf{w}}{\mathbf{w}^T\mathbf{S}_W\mathbf{w}}\mathbf{S}_W\mathbf{w} = J(\mathbf{w})\mathbf{S}_W\mathbf{w} \tag{22.10}$$

$$\Rightarrow \mathbf{S}_W^{-1}\mathbf{S}_B\mathbf{w} = J(\mathbf{w})\mathbf{w} \tag{22.11}$$

**Lưu ý:** Trong (22.11), ta đã giả sử rằng ma trận $\mathbf{S}_W$ là khả nghịch. Điều này không luôn luôn đúng, nhưng có một kỹ thuật nhỏ là xấp xỉ $\mathbf{S}_W$ bởi $\bar{\mathbf{S}}_W = \mathbf{S}_W + \lambda\mathbf{I}$ với $\lambda$ là một số thực dương nhỏ. Ma trận mới này là khả nghịch vì trị riêng nhỏ nhất của nó bằng với trị riêng nhỏ nhất của $\mathbf{S}_W$ cộng với $\lambda$ tức không nhỏ hơn $\lambda > 0$. Điều này được suy ra từ việc $\mathbf{S}_W$ là một ma trận nửa xác định dương. Từ đó, $\bar{\mathbf{S}}_W$ là một ma trận xác định dương vì mọi trị riêng của nó là không nhỏ hơn $\lambda$, và vì thế, nó khả nghịch. Khi tính toán, ta có thể sử dụng nghịch đảo của $\bar{\mathbf{S}}_W$. Kỹ thuật này được sử dụng rất nhiều khi cần sử dụng nghịch đảo của một ma trận nửa xác định dương và chưa biết nó có thực sự là xác định dương hay không.

Quay trở lại với đẳng thức (22.11), vì $J(\mathbf{w})$ là một số vô hướng, ta suy ra $\mathbf{w}$ phải là một vector riêng của $\mathbf{S}_W^{-1}\mathbf{S}_B$ ứng với $J(\mathbf{w})$. Vậy, để hàm mục tiêu là lớn nhất thì $J(\mathbf{w})$ chính là trị riêng lớn nhất của $\mathbf{S}_W^{-1}\mathbf{S}_B$. Dấu bằng xảy ra khi $\mathbf{w}$ là vector riêng ứng với trị riêng lớn nhất đó.

Ta có thể thấy ngay rằng nếu $\mathbf{w}$ là nghiệm của (22.8) thì $k\mathbf{w}$ cũng là nghiệm với $k$ là số thực khác không bất kỳ. Vậy ta có thể chọn $\mathbf{w}$ sao cho $(\mathbf{m}_1 - \mathbf{m}_2)^T\mathbf{w} = L$ với $L$ là trị riêng lớn nhất của $\mathbf{S}_W^{-1}\mathbf{S}_B$ và cũng là giá trị tối ưu của $J(\mathbf{w})$. Khi đó, thay định nghĩa của $\mathbf{S}_B$ ở (22.6) vào (22.11) ta có:

$$L\mathbf{w} = \mathbf{S}_W^{-1}(\mathbf{m}_1 - \mathbf{m}_2)\underbrace{(\mathbf{m}_1 - \mathbf{m}_2)^T\mathbf{w}}_{L} = L\mathbf{S}_W^{-1}(\mathbf{m}_1 - \mathbf{m}_2) \tag{22.12}$$

Điều này nghĩa là ta có thể chọn

$$\mathbf{w} = \alpha\mathbf{S}_W^{-1}(\mathbf{m}_1 - \mathbf{m}_2) \tag{22.13}$$

với $\alpha \ne 0$ bất kỳ. Biểu thức (22.13) còn được biết như là *Fisher’s linear discriminant*, được đặt theo tên nhà khoa học Ronald Fisher (<https://goo.gl/eUk1KS>).

## 22.3 LDA cho bài toán phân lớp nhiều lớp {#lda-nhieu-lop}

### 22.3.1 Xây dựng hàm mục tiêu

Trong mục này, chúng ta sẽ xem xét trường hợp tổng quát của LDA, được gọi là *multi-class LDA*, khi có nhiều hơn hai lớp dữ liệu, $C > 2$. Giả sử rằng chiều của dữ liệu $D$ lớn hơn $C$.

Giả sử rằng chiều mà chúng ta muốn giảm về là $D' < D$ và dữ liệu mới ứng với mỗi điểm dữ liệu $\mathbf{x}$ là:

$$\mathbf{z} = \mathbf{W}^T\mathbf{x} \tag{22.14}$$

với $\mathbf{W} \in \mathbb{R}^{D \times D'}$. Một vài ký hiệu:

- $\mathbf{X}_k, \mathbf{Z}_k = \mathbf{W}^T\mathbf{X}_k$ lần lượt là ma trận dữ liệu của lớp thứ $k$ trong không gian ban đầu và không gian mới với số chiều nhỏ hơn. Mỗi cột tương ứng với một điểm dữ liệu.
- $\mathbf{m}_k = \frac{1}{N_k}\sum_{n \in \mathcal{C}_k} \mathbf{x}_n \in \mathbb{R}^D$ là vector kỳ vọng của lớp thứ $k$ trong không gian ban đầu.
- $\mathbf{e}_k = \frac{1}{N_k}\sum_{n \in \mathcal{C}_k} \mathbf{z}_n = \mathbf{W}^T\mathbf{m}_k \in \mathbb{R}^{D'}$ là vector kỳ vọng của lớp thứ $k$ trong không gian mới.
- $\mathbf{m} \in \mathbb{R}^D$ là vector trung bình của toàn bộ dữ liệu trong không gian ban đầu và $\mathbf{e} \in \mathbb{R}^{D'}$ là vector trung bình trong không gian mới.

<figure id="fig-22-3">
  <img src="/figures/ch22/fig-22-3.jpg" alt="Hình 22.3 LDA cho multi-class">
  <figcaption><strong>Hình 22.3:</strong> LDA cho multi-class classification problem. Mục đích cũng là sự khác nhau giữa các thành phần trong một lớp (within-class) là nhỏ và sự khác nhau giữa các lớp là lớn. Các điểm dữ liệu có màu khác nhau thể hiện các lớp khác nhau.</figcaption>
</figure>

Một trong những cách xây dựng hàm mục tiêu cho multi-class LDA được minh hoạ trong <FigRef figs="22.3">Hình 22.3</FigRef>. Độ phân tán của một tập hợp dữ liệu có thể được coi như tổng bình phương khoảng cách từ mỗi điểm tới vector kỳ vọng của chúng. Nếu tất cả các điểm đều gần vector trung bình của chúng thì độ phân tán của tập dữ liệu đó được coi là nhỏ. Ngược lại, nếu tổng này là lớn, tức trung bình các điểm đều xa trung tâm, tập hợp này có thể được coi là có độ phân tán cao. Dựa vào nhận xét này, ta có thể xây dựng các đại lượng within- và between-class variance như dưới đây.

**Within-class variance** của lớp thứ $k$ có thể được tính như sau:

$$\sigma_k^2 = \sum_{n \in \mathcal{C}_k} \|\mathbf{z}_n - \mathbf{e}_k\|_F^2 = \|\mathbf{Z}_k - \mathbf{E}_k\|_F^2 = \|\mathbf{W}^T(\mathbf{X}_k - \mathbf{M}_k)\|_F^2 \tag{22.15}$$

$$= \text{trace}(\mathbf{W}^T(\mathbf{X}_k - \mathbf{M}_k)(\mathbf{X}_k - \mathbf{M}_k)^T\mathbf{W}) \tag{22.16}$$

Với $\mathbf{E}_k$ một ma trận có các cột giống hệt nhau và bằng với vector trung bình $\mathbf{e}_k$. Có thể nhận thấy $\mathbf{E}_k = \mathbf{W}^T\mathbf{M}_k$ với $\mathbf{M}_k$ là ma trận có các cột giống hệt nhau và bằng với vector trung bình $\mathbf{m}_k$ trong không gian ban đầu. Vậy đại lượng đo within-class trong multi-class LDA có thể được đo bằng:

$$s_W = \sum_{k=1}^{C} \sigma_k^2 = \sum_{k=1}^{C} \text{trace}(\mathbf{W}^T(\mathbf{X}_k - \mathbf{M}_k)(\mathbf{X}_k - \mathbf{M}_k)^T\mathbf{W}) = \text{trace}(\mathbf{W}^T\mathbf{S}_W\mathbf{W}) \tag{22.17}$$

với

$$\mathbf{S}_W = \sum_{k=1}^{C} (\mathbf{X}_k - \mathbf{M}_k)(\mathbf{X}_k - \mathbf{M}_k)^T = \sum_{k=1}^{C} \sum_{n \in \mathcal{C}_k} (\mathbf{x}_n - \mathbf{m}_k)(\mathbf{x}_n - \mathbf{m}_k)^T \tag{22.18}$$

Ma trận $\mathbf{S}_W$ này là một ma trận nửa xác định dương.

**Between-class variance** lớn có thể đạt được nếu tất cả các điểm trong không gian mới đều xa vector trung bình chung $\mathbf{e}$. Việc này cũng có thể đạt được nếu các vector trung bình của mỗi lớp xa các vector trung bình chung (trong không gian mới). Vậy ta có thể định nghĩa đại lượng between-class như sau:

$$s_B = \sum_{k=1}^{C} N_k\|\mathbf{e}_k - \mathbf{e}\|_F^2 = \sum_{k=1}^{C} \|\mathbf{E}_k - \mathbf{E}\|_F^2 \tag{22.19}$$

Ta lấy $N_k$ làm trọng số vì có thể có những lớp có nhiều phần tử so với các lớp còn lại. Chú ý rằng ma trận $\mathbf{E}$ có thể có số cột *linh động*, phụ thuộc vào số cột của ma trận $\mathbf{E}_k$ mà nó đi cùng (và bằng $N_k$).

Lập luận tương tự như (22.17), bạn đọc có thể chứng minh được:

$$s_B = \text{trace}(\mathbf{W}^T\mathbf{S}_B\mathbf{W}) \tag{22.20}$$

với

$$\mathbf{S}_B = \sum_{k=1}^{C} (\mathbf{M}_k - \mathbf{M})(\mathbf{M}_k - \mathbf{M})^T = \sum_{k=1}^{C} N_k(\mathbf{m}_k - \mathbf{m})(\mathbf{m}_k - \mathbf{m})^T \tag{22.21}$$

và số cột của ma trận $\mathbf{M}$ cũng *linh động* theo số cột của $\mathbf{M}_k$. Ma trận này là tổng của các ma trận đối xứng nửa xác định dương, nên nó là một ma trận đối xứng nửa xác định dương.

### 22.3.2 Hàm mục tiêu cho multi-class LDA

Với cách định nghĩa và ý tưởng về within-class variance nhỏ và between-class variance lớn như trên, ta có thể xây dựng bài toán tối ưu

$$\mathbf{W} = \arg\max_{\mathbf{W}} J(\mathbf{W}) = \arg\max_{\mathbf{W}} \frac{\text{trace}(\mathbf{W}^T\mathbf{S}_B\mathbf{W})}{\text{trace}(\mathbf{W}^T\mathbf{S}_W\mathbf{W})} \tag{22.22}$$

Nghiệm cũng được tìm bằng cách giải phương trình đạo hàm hàm mục tiêu bằng 0. Nhắc lại về đạo hàm của hàm trace theo ma trận:

$$\nabla_{\mathbf{W}}\text{trace}(\mathbf{W}^T\mathbf{AW}) = 2\mathbf{AW} \tag{22.23}$$

với $\mathbf{A} \in \mathbb{R}^{D \times D}$ là một ma trận đối xứng.

Với cách tính tương tự như (22.9) - (22.11), ta có:

$$\nabla_{\mathbf{W}}J(\mathbf{W}) = \frac{2(\mathbf{S}_B\mathbf{W}\text{trace}(\mathbf{W}^T\mathbf{S}_W\mathbf{W}) - \text{trace}(\mathbf{W}^T\mathbf{S}_B\mathbf{W})\mathbf{S}_W\mathbf{W})}{(\text{trace}(\mathbf{W}^T\mathbf{S}_W\mathbf{W}))^2} = \mathbf{0} \tag{22.24}$$

$$\Leftrightarrow \mathbf{S}_W^{-1}\mathbf{S}_B\mathbf{W} = J(\mathbf{W})\mathbf{W} \tag{22.25}$$

Từ đó suy ra mỗi cột của $\mathbf{W}$ là một vector riêng của $\mathbf{S}_W^{-1}\mathbf{S}_B$ ứng với trị riêng lớn nhất của ma trận này. Nhận thấy rằng các cột của $\mathbf{W}$ cần phải độc lập tuyến tính. Vì nếu không, dữ liệu trong không gian mới $\mathbf{z} = \mathbf{W}^T\mathbf{x}$ sẽ phụ thuộc tuyến tính và có thể tiếp tục được giảm số chiều. Vậy các cột của $\mathbf{W}$ là các vector độc lập tuyến tính ứng với trị riêng cao nhất của $\mathbf{S}_W^{-1}\mathbf{S}_B$. Câu hỏi đặt ra là: Có nhiều nhất bao nhiêu vector riêng độc lập tuyến tính ứng với trị riêng lớn nhất của $\mathbf{S}_W^{-1}\mathbf{S}_B$? Số lượng này chính là số chiều $D'$ của dữ liệu mới.

Số lượng lớn nhất các vector riêng độc lập tuyến tính ứng với một trị riêng của một ma trận không thể lớn hơn rank của ma trận đó. Dưới đây là một bổ đề quan trọng.

**Bổ đề:**

$$\text{rank}(\mathbf{S}_B) \le C - 1 \tag{22.26}$$

**Chứng minh**[^3]:

Viết lại (22.21) dưới dạng

$$\mathbf{S}_B = \mathbf{PP}^T \tag{22.27}$$

với $\mathbf{P} \in \mathbb{R}^{D \times C}$ mà cột thứ $k$ của nó là $\mathbf{p}_k = \sqrt{N_k}(\mathbf{m}_k - \mathbf{m})$.

Hơn nữa, cột cuối cùng là một tổ hợp tuyến tính của các cột còn lại:

$$\mathbf{m}_C - \mathbf{m} = \mathbf{m}_C - \frac{\sum_{k=1}^{C} N_k\mathbf{m}_k}{N} = \sum_{k=1}^{C-1} \frac{N_k}{N}(\mathbf{m}_k - \mathbf{m}) \tag{22.28}$$

Như vậy ma trận $\mathbf{P}$ có nhiều nhất $C - 1$ cột độc lập tuyến tính, vậy nên rank[^4] của nó không vượt quá $C - 1$. Cuối cùng, $\mathbf{S}_B$ là tích của hai ma trận với rank không quá $C - 1$, nên rank$(\mathbf{S}_B)$ không vượt quá $C - 1$. <span class="qed">$\square$</span>

Từ đó ta có rank$(\mathbf{S}_W^{-1}\mathbf{S}_B) \le$ rank$\mathbf{S}_B \le C - 1$. Vậy số chiều của không gian mới là một số không lớn hơn $C - 1$.

Tóm lại, nghiệm của bài toán multi-class LDA là các vector riêng độc lập tuyến tính ứng với trị riêng cao nhất của $\mathbf{S}_W^{-1}\mathbf{S}_B$.

**Lưu ý:** Có nhiều cách khác nhau để xây dựng hàm mục tiêu cho multi-class LDA dựa trên việc định nghĩa within-class variance nhỏ và between-class variance lớn. Chúng ta đang sử dụng hàm trace để đong đếm hai đại lượng này. Một ví dụ khác về hàm tối ưu là $J(\mathbf{W}) = \text{trace}(s_W^{-1}s_B) = \text{trace}\{(\mathbf{W}\mathbf{S}_W\mathbf{W}^T)^{-1}(\mathbf{W}\mathbf{S}_B\mathbf{W}^T)\}$ [Fuk13]. Hàm số này cũng đạt giá trị lớn nhất khi $\mathbf{W}$ là tập hợp của $D'$ vector riêng ứng với các trị riêng lớn nhất của $\mathbf{S}_W^{-1}\mathbf{S}_B$. Có một điểm chung giữa các cách tiếp cận này là chiều của không gian mới sẽ không vượt quá $C - 1$.

## 22.4 Ví dụ trên Python {#vi-du-python}

Trong mục này, chúng ta sẽ minh hoạ LDA cho bài toán phân lớp nhị phân qua một ví dụ đơn giản với dữ liệu trong không gian hai chiều.

Dữ liệu của hai lớp được tạo như sau:

```python
from __future__ import division, print_function, unicode_literals
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
np.random.seed(22)

means = [[0,  5],  [5, 0]]
cov0 = [[4,  3],  [3, 4]]
cov1 = [[3,  1],  [1, 1]]
N0, N1 = 50, 40
N = N0 + N1
X0 = np.random.multivariate_normal(means[0],  cov0, N0) # each row is a data point
X1 = np.random.multivariate_normal(means[1],  cov1, N1) # each row is a data point
```

Tiếp theo, chúng ta cùng xây dựng các between-class covariance và within-class covariance:

```python
# Build S_B
m0 = np.mean(X0.T, axis = 1, keepdims = True)
m1 = np.mean(X1.T, axis = 1, keepdims = True)

a = (m0 - m1)
S_B = a.dot(a.T)

# Build S_W
A = X0.T - np.tile(m0,(1, N0))
B = X1.T - np.tile(m1,(1, N1))
S_W = A.dot(A.T) + B.dot(B.T)
```

Nghiệm của bài toán là vector riêng ứng với trị riêng lớn nhất của $\mathbf{S}_W^{-1}\mathbf{S}_B$:

```python
_, W = np.linalg.eig(np.linalg.inv(S_W).dot(S_B))
w = W[:,0]
print('w = ', w)
```

*Kết quả:*

```text
w =  [ 0.75091074 -0.66040371]
```

Đường thẳng có phương `w` được minh hoạ bởi đường màu lục trên <FigRef figs="22.4">Hình 22.4</FigRef>. Nghiệm này hợp lý với dữ liệu của bài toán.

<figure id="fig-22-4">
  <img src="/figures/ch22/fig-22-4.jpg" alt="Hình 22.4 Ví dụ minh hoạ LDA hai chiều">
  <figcaption><strong>Hình 22.4:</strong> Ví dụ minh hoạ về LDA trong không gian hai chiều. Đường thẳng màu lục là đường thẳng mà dữ liệu sẽ được chiếu lên. Ta có thể thấy rằng, nếu chiếu lên đường thẳng này, dữ liệu của hai lớp sẽ nằm về hai phía của một điểm trên đường thẳng đó.</figcaption>
</figure>

Để kiểm chứng độ chính xác của nghiệm tìm được, ta cùng so sánh nó với nghiệm tìm được bởi thư viện `sklearn`.

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
X = np.concatenate((X0, X1))
y = np.array([0]*N0 + [1]*N1)
clf = LinearDiscriminantAnalysis()
clf.fit(X, y)
print('w_sklearn  = ', clf.coef_[0]/np.linalg.norm(clf.coef_)) # normalize
```

```text
w_sklearn =  [ 0.75091074 -0.66040371]
```

Ta thấy rằng nghiệm tìm theo công thức và nghiệm tìm theo thư viện là như nhau.

Một ví dụ khác so sánh PCA và LDA có thể được tìm thấy tại *Comparison of LDA and PCA 2D projection of Iris dataset* (<https://goo.gl/tWjAEs>).

## 22.5 Thảo luận {#thao-luan}

- LDA là một phương pháp giảm chiều dữ liệu có sử dụng thông tin về label của dữ liệu. Vì vậy, LDA là một thuật toán supervised.
- Ý tưởng cơ bản của LDA là tìm một không gian mới với số chiều nhỏ hơn không gian ban đầu sao cho hình chiếu của các điểm trong cùng lớp lên không gian mới này là gần nhau trong khi hình chiếu của các điểm của các lớp khác nhau là khác nhau.
- Trong PCA, số chiều của không gian mới có thể là bất kỳ số nào không lớn hơn số chiều và số điểm của dữ liệu. Trong LDA, với bài toán có $C$ classes, số chiều của không gian mới chỉ có thể không vượt quá $C - 1$.
- Với bài toán có hai lớp, từ <FigRef figs="22.1">Hình 22.1</FigRef> ta có thể thấy rằng hai lớp là linearly separable nếu và chỉ nếu tồn tại một đường thẳng và một điểm trên đường thẳng đó (điểm màu lục) sao cho dữ liệu hình chiếu trên đường thẳng của hai lớp nằm về hai phía khác nhau của điểm đó.
- LDA hoạt động rất tốt nếu các lớp là linearly separable. Chất lượng mô hình giảm đi rõ rệt nếu các classes là không linearly separable. Điều này dễ hiểu vì khi đó, chiếu dữ liệu lên phương nào thì cũng bị chồng lấn, và việc tách biệt không thể thực hiện được như ở không gian ban đầu.
- Mặc dù có hạn chế, ý tưởng về *small within-class variance* và *big between-class variance* còn được gọi là *Fisher’s optimization criterion*, được sử dụng rất nhiều trong các thuật toán phân lớp [VM17, VM16, YZFZ11].

[^1]: độ lệch chuẩn là căn bậc hai của phương sai
[^2]: Trong (22.6) và (22.7), chúng ta đã sử dụng đẳng thức $(\mathbf{a}^T\mathbf{b})^2 = (\mathbf{a}^T\mathbf{b})(\mathbf{a}^T\mathbf{b}) = \mathbf{a}^T\mathbf{bb}^T\mathbf{a}$ với $\mathbf{a}, \mathbf{b}$ là hai vectors cùng chiều bất kỳ.
[^3]: Việc chứng minh này không thực sự quan trọng, chỉ phù hợp với những bạn muốn hiểu sâu.
[^4]: Các tính chất của rank có thể được tìm thấy trong Mục 1.8.
