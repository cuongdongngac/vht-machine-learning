---
title: "Chương 18: Neighborhood-based collaborative filtering"
description: "Chương 18: Neighborhood-based collaborative filtering — user-user CF, item-item CF, cosine similarity, MovieLens 100k."
---

# Chương 18: Neighborhood-based collaborative filtering

## 18.1 Giới thiệu {#gioi-thieu}

Trong content-based recommendation system, chúng ta đã làm quen với một hệ thống gợi ý *item* đơn giản dựa trên vector đặc trưng của mỗi *item*. Đặc điểm của content-based recommendation system là việc xây dựng mô hình cho mỗi *user* không phụ thuộc vào các *user* khác mà phụ thuộc vào *profile* của các *item*. Việc làm này có lợi thế là tiết kiệm bộ nhớ và thời gian tính toán. Cách làm này có hai nhược điểm cơ bản. *Thứ nhất,* khi xây dựng mô hình cho một *user*, các hệ thống content-based không tận dụng được thông tin từ các *user* khác. Những thông tin này thường rất hữu ích vì hành vi mua hàng của các *user* thường được nhóm thành một vài nhóm đơn giản. Nếu biết hành vi mua hàng của một vài *user* trong nhóm, hệ thống nên có khả năng *suy luận* ra hành vi của những *user* còn lại. *Thứ hai,* không phải lúc nào chúng ta cũng có thể xây dựng *profile* cho mỗi *item*.

Những nhược điểm này có thể được giải quyết bằng một kỹ thuật có tên là *collaborative filtering*[^1] (CF) [SFHS07, ERK+11]. Trong chương này, chúng ta cùng làm quen với một phương pháp CF có tên là *neighborhood-based collaborative filtering* (NBCF). Chương tiếp theo sẽ trình bày về một phương pháp CF khác có tên *matrix factorization collaborative filtering*. *Khi chỉ nói collaborative filtering, ta sẽ ngầm hiểu rằng đó là neighborhood-based collaborative filtering.*

Ý tưởng của NBCF là xác định *mức độ quan tâm* của một *user* tới một *item* dựa trên hành vi của các *user* khác *gần giống* với *user* này. Việc *gần giống nhau* giữa các *user* có thể được xác định thông qua *mức độ quan tâm* của các *user* này tới các *item* khác mà hệ thống đã biết. Ví dụ, $A, B$ đều thích phim *Cảnh sát hình sự*, đều đã đánh giá bộ phim này 5 sao. Ta đã biết $A$ cũng thích *Người phán xử*, vậy nhiều khả năng $B$ cũng thích bộ phim này.

Các bạn có thể đã hình dung ra, hai câu hỏi quan trọng nhất trong một hệ thống neighborhood-based collaborative filtering là

1. Làm thế nào xác định được *sự giống nhau* giữa hai *user*?
2. Khi đã xác định được các *user gần giống nhau* (*similar user*) rồi, làm thế nào dự đoán được *mức độ quan tâm* của một *user* lên một *item*?

Việc xác định *mức độ quan tâm* của mỗi *user* tới một *item* dựa trên *mức độ quan tâm* của *user tương tự* tới *item* đó còn được gọi là *user-user collaborative filtering*. Có một hướng tiếp cận khác được cho là làm việc hiệu quả hơn là *item-item collaborative filtering*. Trong hướng tiếp cận này, thay vì xác định sự giống nhau giữa các *user*, hệ thống sẽ xác định sự giống nhau giữa các *item*. *Từ đó, hệ thống gợi ý những item gần giống với những item mà user đó có mức độ quan tâm cao.*

Cấu trúc của chương như sau: Mục 18.2 trình bày *user-user collaborative filtering*. Mục 18.3 nêu một số hạn chế của *user-user collaborative filtering* và cách khắc phục bằng *item-item collaborative filtering*. Kết quả của hai phương pháp này được trình bày qua ví dụ trên cơ sở dữ liệu MovieLens 100k trong Mục 18.4. Mục 18.5 thảo luận các ưu nhược điểm của NBCF.

## 18.2 User-user collaborative filtering {#user-user-cf}

### 18.2.1 Hàm xác định độ giống nhau

Công việc quan trọng nhất phải làm trước tiên trong user-user collaborative filtering là phải xác định được *sự giống nhau* (*similarity*) giữa hai *user*. Giả sử dữ liệu duy nhất chúng ta có là *utility matrix* $\mathbf{Y}$, vậy *sự giống nhau* cần được xác định dựa trên các cột tương ứng với hai *user* trong ma trận này. Xét ví dụ trong <FigRef figs="18.1">Hình 18.1</FigRef>.

<figure id="fig-18-1">
  <img src="/figures/ch18/fig-18-1.jpg" alt="Hình 18.1 Ví dụ về utility matrix">
  <figcaption><strong>Hình 18.1:</strong> Ví dụ về utility matrix dựa trên số sao một <em>user</em> đánh giá một <em>item</em>. Một cách trực quan, hành vi của u<sub>0</sub> giống với u<sub>1</sub> hơn là u<sub>2</sub>, u<sub>3</sub>, u<sub>4</sub>, u<sub>5</sub>, u<sub>6</sub>. Từ đó có thể dự đoán rằng u<sub>0</sub> sẽ quan tâm tới i<sub>2</sub> vì u<sub>1</sub> cũng quan tâm tới <em>item</em> này.</figcaption>
</figure>

Giả sử có các *user* từ $u_0$ đến $u_6$ và các *item* từ $i_0$ đến $i_4$ trong đó các số trong mỗi ô vuông thể hiện *số sao mà mỗi user đã đánh giá item* đó với giá trị cao hơn thể hiện *mức độ quan tâm* cao hơn. Các *dấu hỏi chấm* là các giá trị mà hệ thống cần phải *đi tìm*. Đặt *mức độ giống nhau* của hai *user* $u_i, u_j$ là $\text{sim}(u_i, u_j)$. Quan sát đầu tiên có thể nhận thấy là $u_0, u_1$ *thích* $i_0, i_1, i_2$ và *không thích* $i_3, i_4$ cho lắm. Điều ngược lại xảy ra ở các *user* còn lại. Vì vậy, một hàm đo *sự giống nhau similarity function* tốt cần đảm bảo

$$\text{sim}(u_0, u_1) > \text{sim}(u_0, u_i), \forall i > 1. \tag{18.1}$$

Để xác định *mức độ quan tâm* của $u_0$ lên $i_2$, chúng ta nên dựa trên *hành vi* của $u_1$ lên *item* này. *Rất may rằng* $u_1$ *đã thích* $i_2$ nên hệ thống cần *khuyến nghị* $i_2$ tới $u_0$.

Câu hỏi đặt ra là, hàm số *similarity* cần được xây dựng như thế nào? Để đo *similarity* giữa hai *user*, cách thường làm là xây dựng một vector đặc trưng cho mỗi *user* rồi áp dụng một hàm có khả năng đo *similarity* giữa hai vector đó. Chú ý rằng việc xây dựng vector đặc trưng này khác với việc xây dựng *item profile* như trong content-based recommendation systems. Các vector này được xây dựng trực tiếp dựa trên ma trận utility chứ không dùng thêm thông tin bên ngoài như *item profile*. Với mỗi *user*, thông tin duy nhất chúng ta biết là các *rating* mà *user* đó đã thực hiện, tức cột tương ứng với *user* đó trong ma trận utility. Tuy nhiên, khó khăn là các cột này thường có rất nhiều giá trị bị khuyết (các dấu '?' trong <FigRef figs="18.1">Hình 18.1</FigRef>) vì mỗi *user* thường chỉ đánh giá một số lượng rất nhỏ các *item*. Một cách khắc phục là giúp hệ thống ban đầu *ước lượng thô* các giá trị này sao cho việc điền không làm ảnh hưởng nhiều tới *sự giống nhau* giữa hai vector. Việc *ước lượng* này chỉ phục vụ cho việc tính *similarity*, không phải là kết quả cuối cùng hệ thống cần ước lượng.

Vậy mỗi dấu '?' nên được thay bởi giá trị nào để hạn chế việc ước lượng bị sai lệch? Lựa chọn đầu tiên có thể nghĩ đến là thay các dấu '?' bằng giá trị 0. Điều này không thực sự tốt vì giá trị 0 tương ứng với *mức độ quan tâm thấp nhất*; và một *user* chưa đánh giá một *item* không có nghĩa là họ hoàn toàn không quan tâm tới *item* đó. Một giá trị *an toàn* hơn là 2.5 vì nó là trung bình cộng của 0, *mức thấp nhất*, và 5, *mức cao nhất*. Tuy nhiên, giá trị này có hạn chế đối với những *user* dễ tính hoặc khó tính. Những *user* dễ tính có thể đánh giá ba sao cho các *item* họ không thích, ngược lại, những *user* khó tính có thể đánh giá ba sao cho những *item* họ thích. Việc thay đồng loạt các phần tử khuyết bởi 2.5 trong trường hợp này chưa mang lại hiệu quả. Một giá trị khả dĩ hơn cho việc này là ước lượng các phần tử khuyết như là giá trị trung bình mà một *user* đánh giá. Điều này giúp tránh việc một *user* quá khó tính hoặc dễ tính. Và các giá trị ước lượng này phụ thuộc vào từng *user*. Quan sát ví dụ trong <FigRef figs="18.2">Hình 18.2</FigRef>.

<figure id="fig-18-2">
  <img src="/figures/ch18/fig-18-2.jpg" alt="Hình 18.2 Ví dụ User-user Collaborative Filtering">
  <figcaption><strong>Hình 18.2:</strong> Ví dụ mô tả User-user Collaborative Filtering. a) Utility Matrix ban đầu. b) Utility Matrix đã được chuẩn hoá. c) User similarity matrix. d) Dự đoán các (normalized) <em>ratings</em> còn thiếu. e) Ví dụ về cách dự đoán <em>normalized rating</em> của u<sub>1</sub> cho i<sub>1</sub>. f) Dự đoán các (denormalized) <em>ratings</em> còn thiếu.</figcaption>
</figure>

Hàng cuối cùng trong <FigRef figs="18.2">Hình 18.2a</FigRef> là trung bình của các đánh giá của mỗi *user*. Các giá trị cao tương ứng với các *user* dễ tính và ngược lại. Khi đó, *nếu tiếp tục trừ từ mỗi rating đi giá trị trung bình này và thay các giá trị chưa biết bằng 0, ta sẽ được một ma trận utility chuẩn hoá* (*normalized utility matrix*) như trong <FigRef figs="18.2">Hình 18.2b</FigRef>. Việc làm này có một vài ưu điểm:

- Việc trừ đi trung bình cộng của mỗi *cột* khiến mỗi cột có cả những giá trị dương và âm. Những *item* ứng với các giá trị dương có thể được coi như các *item* mà *user* đó quan tâm hơn *so với* những *item* ứng với các giá trị âm. Những *item* mang giá trị bằng 0 chủ yếu ứng với việc *chưa xác định* được *độ quan tâm* của *user* đó.
- *Về mặt kỹ thuật*, số chiều của ma trận utility là rất lớn với hàng triệu *user* và *item*, nếu lưu toàn bộ các giá trị này trong một ma trận thì khả năng cao là sẽ không đủ bộ nhớ. Quan sát thấy rằng vì số lượng đánh giá biết trước thường là một số rất nhỏ so với kích thước của ma trận utility, sẽ tốt hơn nếu chúng ta lưu ma trận này dưới dạng một ma trận *sparse*, tức chỉ lưu các giá trị khác không và vị trí của chúng. Vì vậy, tốt hơn hết, các dấu '?' nên được thay bằng giá trị '0', tức chưa xác định liệu *user* có thích *item* hay không. Việc này không những tối ưu bộ nhớ mà việc tính toán ma trận *similarity* sau này cũng hiệu quả hơn. Ở đây, phần tử ở hàng thứ $i$, cột thứ $j$ của ma trận *similarity* là độ *similarity* của *user* thứ $i$ và thứ $j$.

Sau khi dữ liệu đã được chuẩn hoá, hàm *similarity* thường được sử dụng là *cosine similarity*:

$$\text{cosine\_similarity}(\mathbf{u}_1, \mathbf{u}_2) = \cos(\mathbf{u}_1, \mathbf{u}_2) = \frac{\mathbf{u}_1^T\mathbf{u}_2}{\lVert\mathbf{u}_1\rVert_2\cdot\lVert\mathbf{u}_2\rVert_2} \tag{18.2}$$

Trong đó $\mathbf{u}_{1, 2}$ là các vector tương ứng với *user* 1 và *user* 2 như ở trên. Có một hàm trong Python phục vụ cách tính giá trị này một cách hiệu quả, chúng ta sẽ thấy trong phần lập trình.

Mức độ *similarity* của hai vector là một số thực trong đoạn $[-1, 1]$. Giá trị bằng 1 thể hiện hai vector hoàn toàn *similar* nhau. Hàm số $\cos$ của một góc bằng 1 nghĩa là góc giữa hai vector bằng 0, tức hai vector có cùng phương và cùng hướng. Giá trị $\cos$ bằng $-1$ thể hiện hai vector này hoàn toàn trái ngược nhau, tức cùng phương nhưng khác *hướng*. Điều này đồng nghĩa với việc *nếu hành vi của hai user là hoàn toàn ngược nhau thì mức độ similarity giữa hai vector đó là thấp nhất.*

Ví dụ về *cosine similarity* của các *user* (đã được chuẩn hoá) trong <FigRef figs="18.2">Hình 18.2b</FigRef> được cho trong <FigRef figs="18.2">Hình 18.2c</FigRef>. Ma trận *similarity* $\mathbf{S}$ là một ma trận đối xứng vì $\cos$ là một *hàm chẵn*[^2], và nếu *user* $A$ giống *user* $B$ thì điều ngược lại cũng đúng. Các ô màu xanh trên đường chéo đều là $\cos$ của góc giữa một vector và chính nó, tức $\cos(0) = 1$. Khi tính toán ở các bước sau, chúng ta không cần quan tâm tới các giá trị 1 này. Tiếp tục quan sát các vector hàng tương ứng với $u_0, u_1, u_2$, chúng ta sẽ thấy một vài điều thú vị:

- $u_0$ gần với $u_1$ và $u_5$ (*độ giống nhau là dương*) hơn các *user* còn lại. Việc *similarity* cao giữa $u_0$ và $u_1$ là dễ hiểu vì cả hai đều có xu hướng quan tâm tới $i_0, i_1, i_2$ hơn các *item* còn lại. Việc $u_0$ gần với $u_5$ *thoạt đầu có vẻ vô lý* vì $u_5$ đánh giá thấp các *item* mà $u_0$ đánh giá cao (<FigRef figs="18.2">Hình 18.2a</FigRef>); tuy nhiên khi nhìn vào ma trận utility đã chuẩn hoá ở <FigRef figs="18.2">Hình 18.2b</FigRef>, ta thấy rằng điều này là hợp lý vì *item* duy nhất mà cả hai *user* này đã cung cấp thông tin là $i_1$ với các giá trị tương ứng đều là *tích cực*.
- $u_1$ gần với $u_0$ và xa các *user* còn lại.
- $u_2$ gần với $u_3, u_4, u_5, u_6$ và xa các *user* còn lại.

Từ ma trận *similarity* này, chúng ta có thể phân nhóm các *user* ra làm hai nhóm $(u_0, u_1)$ và $(u_2, u_3, u_4, u_5, u_6)$. Vì ma trận $\mathbf{S}$ này nhỏ nên chúng ta có thể dễ dàng quan sát thấy điều này; khi số *user* lớn hơn, việc xác định bằng mắt thường là không khả thi. Việc xây dựng thuật toán phân nhóm các *user* (*users clustering*) sẽ được trình bày trong chương tiếp theo.

Có một *chú ý quan trọng* ở đây là khi số lượng *user* lớn, ma trận $\mathbf{S}$ cũng rất lớn và nhiều khả năng là không có đủ bộ nhớ để lưu trữ, ngay cả khi chỉ lưu hơn một nửa số các phần tử của ma trận đối xứng này. Với các trường hợp đó, với mỗi *user*, chúng ta chỉ cần tính và lưu kết quả của một hàng của *similarity matrix*, tương ứng với việc *độ giống nhau* giữa *user* đó và các *user* còn lại.

### 18.2.2 Điền các giá trị khuyết trong ma trận utility

Việc *dự đoán mức độ quan tâm* (*predicted rating*) của một *user* lên một *item* dựa trên các *user gần nhất* này rất giống với những gì chúng ta thấy trong *K-nearest neighbors* (KNN) với hàm khoảng cách là *cosine similarity*. Tương tự như KNN, NBCF cũng dùng thông tin của $k$ *user* lân cận để dự đoán. Tất nhiên, để đánh giá độ quan tâm của một *user* lên một *item*, chúng ta chỉ quan tâm tới các *user* trong lân cận *đã đánh giá item* đó. *Giá trị cần điền* thường được xác định là *trung bình có trọng số* của các *rating đã chuẩn hoá*. Có một *điểm cần lưu ý*, trong KNN, các trọng số được xác định dựa trên khoảng cách giữa hai điểm, và các khoảng cách này là các số không âm. Trong NBCF, các trọng số được xác định dựa trên *similarity* giữa hai *user*, những trọng số này có thể nhỏ hơn 0. Công thức phổ biến được sử dụng để dự đoán số sao mà *user* $u$ đánh giá *item* $i$ là[^3]

$$\hat{y}_{i,u} = \frac{\sum_{u_j \in \mathcal{N}(u,i)}\bar{y}_{i,u_j}\text{sim}(u, u_j)}{\sum_{u_j \in \mathcal{N}(u,i)}|\text{sim}(u, u_j)|} \tag{18.3}$$

trong đó $\mathcal{N}(u, i)$ là tập hợp $k$ *user* gần giống nhất, tức có *similarity* cao nhất của $u$ *đã đánh giá* $i$. <FigRef figs="18.2">Hình 18.2d</FigRef> thể hiện việc điền các giá trị còn thiếu trong ma trận utility đã chuẩn hoá. Các ô màu nền đỏ thể hiện các giá trị dương, tức các *item* mà có thể *user* đó quan tâm. Ở đây, *ngưỡng* được lấy là 0, *ngưỡng* này hoàn toàn có thể được thay đổi tuỳ thuộc vào việc ta muốn gợi ý nhiều hay ít *item*.

Một ví dụ về việc tính *normalized rating* của $u_1$ cho $i_1$ được cho trong <FigRef figs="18.2">Hình 18.2e</FigRef> với số *nearest neighbors* là $k = 2$. Các bước thực hiện như sau

1. Xác định các *user* đã đánh giá $i_1$, chúng là $u_0, u_3, u_5$.
2. Mức độ *similarity* của $u_1$ với các *user* này lần lượt là $\{0.83, -0.40, -0.23\}$. Hai ($k = 2$) giá trị lớn nhất là $0.83$ và $-0.23$ tương ứng với $u_0$ và $u_5$.
3. Xác định các đánh giá (đã chuẩn hoá) của $u_0$ và $u_5$ cho $i_1$, ta thu được hai giá trị lần lượt là $0.75$ và $0.5$.
4. Dự đoán kết quả

$$\hat{y}_{i_1,u_1} = \frac{0.83 \times 0.75 + (-0.23) \times 0.5}{0.83 + |-0.23|} \approx 0.48 \tag{18.4}$$

Việc quy đổi các giá trị đánh giá *đã chuẩn hoá* về thang 5 có thể được thực hiện bằng cách cộng các cột của ma trận $\hat{\mathbf{Y}}$ với *giá trị đánh giá trung bình* của mỗi *user* như đã tính trong <FigRef figs="18.2">Hình 18.2a</FigRef>. Việc hệ thống quyết định gợi ý *item* nào cho mỗi *user* có thể được xác định bằng nhiều cách khác nhau. Hệ thống có thể sắp xếp các *item* *chưa được đánh giá* theo độ giảm dần của *predicted rating*, hoặc có thể chỉ chọn các *item* có *normalized predicted rating* dương–tương ứng với việc *user* này có nhiều khả năng thích hơn.

## 18.3 Item-item collaborative filtering {#item-item-cf}

User-user CF có một số hạn chế như sau:

- Khi số lượng *user* lớn hơn số lượng *item* rất nhiều (*điều này thường xảy ra*), kích thước ma trận *similarity* là rất lớn (mỗi chiều của ma trận này có số phần tử chính bằng số *user*). Việc lưu trữ một ma trận với kích thước lớn nhiều khi không khả thi.
- Ma trận utility $\mathbf{Y}$ thường rất *sparse*, tức chỉ có một tỉ lệ nhỏ các phần tử đã biết. Với số lượng *user* rất lớn so với số lượng *item*, rất nhiều cột của ma trận này có rất ít, thậm chí không có phần tử khác 0 vì các *user* thường *lười* đánh giá *item*. Cũng chính vì thế, một khi *user* đó thay đổi các *rating* trước đó hoặc đánh giá thêm *item*, trung bình cộng các *rating* cũng như vector chuẩn hoá tương ứng với *user* này thay đổi nhiều. Kéo theo đó, việc tính toán ma trận *similarity*, vốn tốn nhiều bộ nhớ và thời gian, cũng cần được thực hiện lại.

Có một cách tiếp cận khác, thay vì tìm sự giống nhau giữa các *user*, ta có thể tìm sự giống nhau giữa các *item*. Từ đó nếu một *user* thích một *item* thì hệ thống nên gợi ý các *item* tương tự tới *user* đó. Việc này có một số ưu điểm:

- Khi số lượng *item* nhỏ hơn số lượng *user*, ma trận similarity có kích thước nhỏ hơn, việc này khiến việc lưu trữ và tính toán ở các bước sau được thực hiện một cách hiệu quả hơn.
- Cũng giả sử rằng số lượng *item* ít hơn số lượng *user*. Vì tổng lượng đánh giá là không đổi, số lượng trung bình các *item* được đánh giá bởi một *user* sẽ ít hơn số lượng trung bình các *user* đã đánh giá một *item*. Nói cách khác, nếu ma trận utility có số hàng ít hơn số cột, số lượng phần tử trung bình đã biết trong mỗi hàng sẽ nhiều hơn số lượng phần tử trung bình đã biết trong mỗi cột. Kéo theo đó, thông tin về mỗi *item* là nhiều hơn thông tin về mỗi *user*, việc tính độ *similarity* giữa các hàng cũng đáng tin cậy hơn. Hơn nữa, giá trị trung bình của mỗi hàng cũng thay đổi ít hơn khi có thêm một vài đánh giá. Như vậy, việc cập nhật ma trận similarity có thể được thực hiện ít thường xuyên hơn.

Cách tiếp cận thứ hai này được gọi là *item-item collaborative filtering* (item-item CF). Khi số lượng *item* ít hơn số lượng *user*, phương pháp này được ưu tiên sử dụng hơn.

Quy trình dự đoán các đánh giá bị khuyết cũng tương tự như trong user-user CF, chỉ khác là bây giờ ta cần tính độ *giống nhau* giữa các hàng.

<CalloutBox type="note" title="Liên hệ giữa item-item CF và user-user CF">
*Về mặt tính toán, item-item CF có thể nhận được từ user-user CF bằng cách chuyển vị (transpose) ma trận utility, và coi như item đang đánh giá ngược user. Sau khi tính ra kết quả cuối cùng, ta lại chuyển vị một lần nữa để thu được kết quả.*
</CalloutBox>

<FigRef figs="18.3">Hình 18.3</FigRef> mô tả quy trình này với ví dụ nêu ở phần trên.

Có một *điểm thú vị* trong ma trận *similarity* ở <FigRef figs="18.3">Hình 18.3c</FigRef> là có các phần tử trong hai khu vực hình vuông xanh và đỏ đều là các số không âm, các phần tử bên ngoài là các số âm. Việc này thể hiện rằng các *item* có thể được chia thành hai nhóm rõ rệt với những *item* có *similarity* không âm trong một nhóm gộp vào một nhóm. Như vậy, một cách vô tình, chúng ta đã thực hiện việc *item clustering*. Việc này sẽ giúp ích rất nhiều trong việc dự đoán ở phần sau vì các *item* gần giống nhau rất có thể đã được phân vào một nhóm.

Kết quả cuối cùng về việc chọn *item* nào để *recommend* cho mỗi *user* được thể hiện bởi các ô màu đỏ trong <FigRef figs="18.3">Hình 18.3d</FigRef>. Kết quả này có khác một chút so với kết quả tìm được bởi user-user CF ở hai cột cuối cùng tương ứng với $u_5, u_6$. *Dường như* kết quả này *hợp lý* hơn vì từ *utility matrix*, ta nhận thấy có hai nhóm *user* thích hai nhóm *item* khác nhau. Nhóm thứ nhất là $u_0$ và $u_1$; nhóm thứ hai là các *user* còn lại.

<figure id="fig-18-3">
  <img src="/figures/ch18/fig-18-3.jpg" alt="Hình 18.3 Ví dụ item-item CF">
  <figcaption><strong>Hình 18.3:</strong> Ví dụ mô tả item-item CF. a) Ma trận utility ban đầu. b) Ma trận utility đã được chuẩn hoá. c) Item similarity matrix. d) Dự đoán các (normalized) <em>rating</em> còn thiếu.</figcaption>
</figure>

Mục 18.4 sau đây mô tả cách lập trình cho NBCF trên Python. Chú ý rằng thư viện `sklearn` chưa hỗ trợ các module cho recommendation system. Một thư viện khác khá tốt trên Python bạn đọc có thể tham khảo là `surprise` (<http://surpriselib.com/>).

## 18.4 Lập trình trên Python {#lap-trinh-python}

Thuật toán collaborative filtering trong chương này tương đối đơn giản và không chứa bài toán tối ưu nào. Chúng ta tiếp tục sử dụng bộ cơ sở dữ liệu MovieLens 100k như trong chương trước. Dưới đây là đoạn code thể hiện `class` `uuCF` cho user-user collaborative filtering. Có hai phương thức chính của `class` này là `fit`–tính ma trận similarity, và `pred`–dự đoán số sao mà một *user* sẽ đánh giá một *item*.

```python
from __future__ import print_function
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse

class uuCF(object):
    def __init__(self, Y_data, k, sim_func = cosine_similarity):
        self.Y_data = Y_data  # a 2d array of shape (n_users, 3)
                # each row of Y_data has form [user_id, item_id, rating]
        self.k        = k  # number of neighborhood
        self.sim_func = sim_func  # similarity function, default: cosine_similarity
        self.Ybar     = None  # normalize data
        self.n_users  = int(np.max(self.Y_data[:, 0])) + 1  # number of users
        self.n_items  = int(np.max(self.Y_data[:, 1])) + 1  # number of items

    def fit(self):
        # normalized Y_data -> Ybar
        users = self.Y_data[:, 0]  # all users - first column of Y_data
        self.Ybar = self.Y_data.copy()
        self.mu = np.zeros((self.n_users,))
        for n in xrange(self.n_users):
            # row indices of ratings made by user n
            ids      = np.where(users == n)[0].astype(np.int32)
            # indices of all items rated by user n
            item_ids = self.Y_data[ids, 1]
            # ratings made by user n
            ratings  = self.Y_data[ids, 2]
            # avoid zero division
            self.mu[n] = np.mean(ratings) if ids.size > 0 else 0
            self.Ybar[ids, 2] = ratings - self.mu[n]

        ## form the rating matrix as a sparse matrix.
        # see more: https://goo.gl/i2mmT2
        self.Ybar = sparse.coo_matrix((self.Ybar[:, 2],
        (self.Ybar[:, 1], self.Ybar[:, 0])), (self.n_items, self.n_users)).tocsr()
        self.S = self.sim_func(self.Ybar.T, self.Ybar.T)

    def pred(self, u, i):
        """ predict the rating of user u for item i"""
        # find item i
        ids = np.where(self.Y_data[:, 1] == i)[0].astype(np.int32)
        # all users who rated i
        users_rated_i = (self.Y_data[ids, 0]).astype(np.int32)
        # similarity of u and users who rated i
        sim       = self.S[u, users_rated_i]
        # most k similar users
        nns       = np.argsort(sim)[-self.k:]
        nearest_s = sim[nns]  # and the corresponding similarities
        # the corresponding ratings
        r         = self.Ybar[i, users_rated_i[nns]]
        eps       = 1e-8  # a small number to avoid zero division
        return (r*nearest_s).sum()/(np.abs(nearest_s).sum() + eps) + self.mu[u]
```

Tiếp theo, ta áp dụng vào MovieLens 100k:

```python
r_cols = ['user_id', 'movie_id', 'rating', 'unix_timestamp']
ratings_base = pd.read_csv('ml-100k/ua.base', sep='\t', names=r_cols)
ratings_test = pd.read_csv('ml-100k/ua.test', sep='\t', names=r_cols)

rate_train = ratings_base.as_matrix()
rate_test = ratings_test.as_matrix()

# indices start from 0
rate_train[:, :2] -= 1
rate_test[:, :2] -= 1

rs = uuCF(rate_train, k = 40)
rs.fit()

n_tests = rate_test.shape[0]
SE = 0  # squared error
for n in xrange(n_tests):
    pred = rs.pred(rate_test[n, 0], rate_test[n, 1])
    SE += (pred - rate_test[n, 2])**2

RMSE = np.sqrt(SE/n_tests)
print('User-user CF, RMSE =', RMSE)
```

*Kết quả:*

```text
User-user CF, RMSE = 0.976614028929
```

Như vậy, trung bình mỗi *rating* bị dự đoán sai lệch khoảng 0.976. Kết quả này có tốt hơn kết quả có được bởi content-based recommendation system.

Tiếp theo, chúng ta áp dụng item-item CF vào tập cơ sở dữ liệu này. Để áp dụng item-item CF, chúng ta chỉ cần chuyển vị ma trận utility. Trong trường hợp này, vì ma trận utility được lưu dưới dạng `[user_id, item_id, rating]` nên ta chỉ cần đổi chỗ cột thứ nhất cho cột thứ hai của `Y_data`:

```python
rate_train = rate_train[:, [1, 0, 2]]
rate_test  = rate_test[:, [1, 0, 2]]

rs = uuCF(rate_train, k = 40)
rs.fit()

n_tests = rate_test.shape[0]
SE = 0  # squared error
for n in xrange(n_tests):
    pred = rs.pred(rate_test[n, 0], rate_test[n, 1])
    SE += (pred - rate_test[n, 2])**2

RMSE = np.sqrt(SE/n_tests)
print('Item-item CF, RMSE =', RMSE)
```

*Kết quả:*

```text
Item-item CF, RMSE = 0.968846083868
```

Như vậy, trong trường hợp này item-item collaborative filtering cho kết quả tốt hơn, ngay cả khi số *item* (1682) lớn hơn số lượng *user* (943). Với các bài toán khác, chúng ta nên thử cả hai trên một tập validation và chọn ra phương pháp cho kết quả tốt hơn. Chúng ta cũng có thể thay *kích thước lân cận* $k$ bằng các giá trị khác và so sánh các kết quả.

## 18.5 Thảo luận {#thao-luan}

- CF là một phương pháp gợi ý *item* với *ý tưởng chính* dựa trên hành vi của các *user* tương tự khác lên cùng một *item*. Việc suy ra này được thực hiện dựa trên ma trận *similarity* đo độ giống nhau giữa các *user*.
- Để tính ma trận similarity, trước tiên ta cần chuẩn hoá dữ liệu. Phương pháp phổ biến là *mean offset*, tức trừ các *ratings* đi giá trị trung bình mà một *user* đưa ra cho các *item*.
- Similarity function thường được dùng là **cosine similarity**.
- Một hướng tiếp cận tương tự là thay vì đi tìm các *user* gần giống với một *user* (user-user CF), ta đi tìm các *item* gần với một *item* cho trước (item-item CF). Trên thực tế, item-item CF thường cho kết quả tốt hơn.
- Source code của chương này có thể được tìm thấy tại <https://goo.gl/vGKjbo>.

### Đọc thêm

1. M. Ekstrand *et al.*, *Collaborative filtering recommender systems.* (<https://goo.gl/GVn8av>) Foundations and Trends® in Human–Computer Interaction 4.2 (2011): 81-173.

[^1]: Tiếng Việt có tài liệu dịch là *lọc cộng hưởng*.
[^2]: Một hàm số $f: \mathbb{R} \to \mathbb{R}$ được gọi là *chẵn* nếu $f(x) = f(-x), \forall x \in \mathbb{R}$.
[^3]: Sự khác biệt so với trung bình có trọng số là mẫu số có sử dụng trị tuyệt đối để xử lý các số âm.
