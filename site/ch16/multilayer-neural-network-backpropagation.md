---
title: "Chương 16: Multilayer neural network và backpropagation"
description: "Chương 16: Multilayer neural network và backpropagation — biểu diễn hàm XOR, ký hiệu MLP, activation function, lan truyền ngược, ví dụ Python, weight decay."
---

# Chương 16: Multilayer neural network và backpropagation

## 16.1 Giới thiệu {#gioi-thieu}

### 16.1.1 Perceptron cho các hàm logic cơ bản

Chúng ta cùng xét khả năng biểu diễn của perceptron (PLA) cho các bài toán biểu diễn các hàm logic nhị phân: NOT, AND, OR, và XOR[^1]. Để có thể sử dụng perceptron (với đầu ra là 1 hoặc -1), chúng ta sẽ thay các giá trị bằng 0 (false) tại đầu ra của các hàm này bởi -1. Quan sát hàng trên của <FigRef figs="16.1">Hình 16.1</FigRef>, các điểm hình vuông màu xanh là các điểm có nhãn bằng 1, các điểm hình tròn màu đỏ là các điểm có nhãn bằng -1. Hàng dưới của <FigRef figs="16.1">Hình 16.1</FigRef> là các mô hình perceptron với các hệ số tương ứng.

Nhận thấy rằng với các bài toán NOT, AND, và OR, dữ liệu hai lớp là linearly separable, vì vậy ta có thể tìm được các hệ số cho perceptron giúp biểu diễn chính xác mỗi hàm số. Chẳng hạn với hàm NOT, khi $x_1 = 0$, ta có $a = \text{sgn}(-2 \times 0 + 1) = 1$; khi $x_1 = 1$, $a = \text{sgn}(-2 \times 1 + 1) = -1$. Trong cả hai trường hợp, đầu ra dự đoán đều giống với đầu ra thực sự. Bạn đọc có thể tự kiểm chứng các hệ số với hàm AND và OR.

<figure id="fig-16-1">
  <img src="/figures/ch16/fig-16-1.jpg" alt="Hình 16.1 Biểu diễn các hàm logic cơ bản bằng perceptron">
  <figcaption><strong>Hình 16.1:</strong> Biểu diễn các hàm logic cơ bản sử dụng perceptron learning algorithm.</figcaption>
</figure>

### 16.1.2 Biểu diễn hàm XOR với nhiều perceptron

Hàm XOR, vì dữ liệu không linearly separable, không thể biểu diễn bằng một perceptron. Nếu thay perceptron bằng logistic regression tức thay hàm kích hoạt từ hàm sgn sang hàm *sigmoid*, ta cũng không tìm được các hệ số thỏa mãn, vì về bản chất, logistic regression (hay cả softmax regression) cũng chỉ tạo ra các ranh giới có dạng tuyến tính. Như vậy là các mô hình neural network chúng ta đã biết không thể biểu diễn được hàm số logic đơn giản này.

Nhận thấy rằng *nếu cho phép sử dụng hai đường thẳng*, bài toán biểu diễn hàm XOR có thể được giải quyết như <FigRef figs="16.2">Hình 16.2</FigRef>. Các hệ số tương ứng với hai đường thẳng trong <FigRef figs="16.2">Hình 16.2a</FigRef> được minh họa trên <FigRef figs="16.2">Hình 16.2b</FigRef> bằng các mũi tên xuất phát từ các điểm màu lục và cam. Đầu ra $a_1^{(1)}$ bằng 1 với các điểm nằm về phía (+) của đường thẳng $3 - 2x_1 - 2x_2 = 0$, bằng -1 với các điểm nằm về phía (-). Tương tự, đầu ra $a_2$ bằng 1 với các điểm nằm về phía (+) của đường thẳng $-1 + 2x_1 + 2x_2 = 0$. Như vậy, hai đường thẳng ứng với hai perceptron này tạo ra hai đầu ra tại các node $a_1^{(1)}, a_2^{(1)}$. Vì hàm XOR chỉ có một đầu ra nên ta cần làm thêm một bước nữa: coi $a_1, a_2$ như là đầu vào của một perceptron khác. Trong perceptron mới này, input là các node màu cam (đừng quên bias node luôn có giá trị bằng 1), đầu ra là node màu đỏ. Các hệ số được cho trên <FigRef figs="16.2">Hình 16.2b</FigRef>. Kiểm tra lại một chút, với các điểm hình vuông xanh (<FigRef figs="16.2">Hình 16.2a</FigRef>), $a_1^{(1)} = a_2^{(1)} = 1$, khi đó $a^{(2)} = \text{sgn}(-1 + 1 + 1) = 1$. Với các điểm hình tròn đỏ, vì $a_1^{(1)} = -a_2^{(1)}$ nên $a^{(2)} = \text{sgn}(-1 + a_1^{(1)} + a_2^{(1)}) = \text{sgn}(-1) = -1$. Trong cả hai trường hợp, đầu ra dự đoán đều giống với đầu ra thực sự. Vậy, nếu sử dụng ba perceptron tương ứng với các đầu ra $a_1^{(1)}, a_2^{(1)}, a^{(2)}$, ta sẽ biểu diễn được hàm XOR. Ba perceptron kể trên được xếp vào hai *layers*. Layer thứ nhất: đầu vào - lục, đầu ra - cam. Layer thứ hai: đầu vào - cam, đầu ra - đỏ. Ở đây, đầu ra của layer thứ nhất chính là đầu vào của layer thứ hai. Tổng hợp lại ta được một mô hình mà ngoài layer đầu vào (lục) và đầu ra (đỏ), ta còn có một layer nữa (cam).

<figure id="fig-16-2">
  <img src="/figures/ch16/fig-16-2.jpg" alt="Hình 16.2 Ba perceptron biểu diễn hàm XOR">
  <figcaption><strong>Hình 16.2:</strong> Ba perceptron biểu diễn hàm XOR.</figcaption>
</figure>

Một neural network với nhiều hơn hai layer còn được gọi là *multilayer neural network*, *multilayer perceptrons* (MLPs), *deep feedforward network* hoặc *feedforward neural network*. Từ *feedforward* được hiểu là dữ liệu đi *thẳng* từ đầu vào tới đầu ra theo các mũi tên mà *không quay* lại ở điểm nào, tức là network có dạng một *acyclic graph* (đồ thị không chứa chu trình kín). Tên gọi *perceptron* ở đây có thể gây nhầm lẫn một chút[^2], vì cụm từ này để chỉ neural network với nhiều layer và mỗi layer không nhất thiết, nếu không muốn nói là rất hiếm khi, là một hoặc nhiều perceptron. Hàm kích hoạt có thể là các hàm phi tuyến khác thay vì hàm sgn.

Cụ thể hơn, một multilayer neural network là một neural network có nhiều layer, làm nhiệm vụ xấp xỉ mối quan hệ giữa các cặp $(\mathbf{x}, \mathbf{y})$ trong tập huấn luyện bằng một hàm số có dạng

$$\mathbf{y} \approx g^{(L)}\left(g^{(L-1)}\left(\dots\left(g^{(2)}\left(g^{(1)}(\mathbf{x})\right)\right)\right)\right), \tag{16.1}$$

Trong đó, layer thứ nhất đóng vai trò như hàm $\mathbf{a}^{(1)} \triangleq g^{(1)}(\mathbf{x})$; layer thứ hai đóng vai trò như hàm $\mathbf{a}^{(2)} \triangleq g^{(2)}(g^{(1)}(\mathbf{x})) = g^{(2)}(\mathbf{a}^{(1)})$, v.v..

Trong phạm vi cuốn sách, chúng ta quan tâm tới các layer đóng vai trò như các hàm có dạng

$$g^{(l)}(\mathbf{a}^{(l-1)}) = f^{(l)}(\mathbf{W}^{(l)T}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}) \tag{16.2}$$

với $\mathbf{W}^{(l)}, \mathbf{b}^{(l)}$ là ma trận và vector với số chiều phù hợp, $f^{(l)}$ là một hàm số được gọi là *hàm kích hoạt* (*activation function*).

**Một vài lưu ý:**

- Để cho đơn giản, chúng ta sử dụng ký hiệu $\mathbf{W}^{(l)T}$ để thay cho $(\mathbf{W}^{(l)})^T$ (ma trận chuyển vị). Trong <FigRef figs="16.2">Hình 16.2b</FigRef>, ký hiệu ma trận $\mathbf{W}^{(2)}$ được sử dụng, mặc dù đúng ra nó phải là vector, để biểu diễn tổng quát cho trường hợp output layer có thể có nhiều hơn một node. Tương tự với bias $\mathbf{b}^{(2)}$.
- Khác với các chương trước về neural network, khi làm việc với multilayer neural network, ta nên tách riêng phần bias và ma trận hệ số. Điều này đồng nghĩa với việc vector input $\mathbf{x}$ là vector KHÔNG mở rộng.

Đầu ra của multilayer neural network loại này ứng với một đầu vào $\mathbf{x}$ có thể được tính theo

$$\mathbf{a}^{(0)} = \mathbf{x} \tag{16.3}$$

$$\mathbf{z}^{(l)} = \mathbf{W}^{(l)T}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}, l = 1, 2, \dots, L \tag{16.4}$$

$$\mathbf{a}^{(l)} = f^{(l)}(\mathbf{z}^{(l)}), l = 1, 2, \dots, L \tag{16.5}$$

$$\hat{\mathbf{y}} = \mathbf{a}^{(L)} \tag{16.6}$$

Đây chính là đầu ra dự đoán. Bước này được gọi là *feedforward* vì cách tính toán được thực hiện từ đầu đến cuối của network. Hàm mất mát sẽ đạt giá trị nhỏ khi đầu ra này gần với đầu ra thực sự. Tuỳ vào bài toán, là classification hoặc regression, chúng ta cần thiết kế các hàm mất mát phù hợp.

## 16.2 Các ký hiệu và khái niệm {#ky-hieu-va-khai-niem}

### 16.2.1 Layer

Ngoài *input layer* và *output layer*, một multilayer neural network có thể có nhiều *hidden layer* ở giữa. Các *hidden layer* theo thứ tự từ input layer đến output layer được đánh số thứ tự là *hidden layer 1*, *hidden layer 2*, v.v.. <FigRef figs="16.3">Hình 16.3</FigRef> là một ví dụ về một multilayer neural network với hai hidden layer.

<figure id="fig-16-3">
  <img src="/figures/ch16/fig-16-3.jpg" alt="Hình 16.3 MLP với hai hidden layer">
  <figcaption><strong>Hình 16.3:</strong> MLP với hai hidden layers (các biases đã bị ẩn).</figcaption>
</figure>

Số lượng layer trong một multilayer neural network, được ký hiệu là $L$, được tính bằng số hidden layer cộng với một. Khi đếm số layer của một multilayer neural network, ta không tính input layer. Trong <FigRef figs="16.3">Hình 16.3</FigRef>, $L = 3$.

### 16.2.2 Units

Quan sát <FigRef figs="16.4">Hình 16.4</FigRef>, mỗi *node* hình tròn trong một *layer* được gọi là một *unit*. Unit ở input layer, các hidden layer, và output layer được lần lượt gọi là *input unit*, *hidden unit*, và *output unit*. Đầu vào của hidden layer thứ $l$ được ký hiệu bởi $\mathbf{z}^{(l)}$, đầu ra của mỗi unit thường được ký hiệu là $\mathbf{a}^{(l)}$ (thể hiện *activation*, tức giá trị của mỗi unit sau khi ta áp dụng activation function lên đầu vào $\mathbf{z}^{(l)}$). Đầu ra của unit thứ $i$ trong layer thứ $l$ được ký hiệu là $a_i^{(l)}$. Giả sử thêm rằng số unit trong layer thứ $l$ (không tính bias) là $d^{(l)}$. Vector biểu diễn output của layer thứ $l$ được ký hiệu là $\mathbf{a}^{(l)} \in \mathbb{R}^{d^{(l)}}$.

<figure id="fig-16-4">
  <img src="/figures/ch16/fig-16-4.jpg" alt="Hình 16.4 Các ký hiệu trong multilayer neural network">
  <figcaption><strong>Hình 16.4:</strong> Các ký hiệu sử dụng trong multilayer neural network.</figcaption>
</figure>

### 16.2.3 Weights và Biases

Có $L$ ma trận trọng số cho một multilayer neural network có $L$ layer. Các ma trận này được ký hiệu là $\mathbf{W}^{(l)} \in \mathbb{R}^{d^{(l-1)} \times d^{(l)}}, l = 1, 2, \dots, L$ trong đó $\mathbf{W}^{(l)}$ thể hiện các *kết nối* từ layer thứ $l - 1$ tới layer thứ $l$ (nếu ta coi input layer là layer thứ 0). Cụ thể hơn, phần tử $w_{ij}^{(l)}$ thể hiện kết nối từ node thứ $i$ của layer thứ $(l - 1)$ tới node thứ $j$ của layer thứ $(l)$. Các bias của layer thứ $(l)$ được ký hiệu là $\mathbf{b}^{(l)} \in \mathbb{R}^{d^{(l)}}$. Các trọng số này được ký hiệu như trên <FigRef figs="16.4">Hình 16.4</FigRef>. Khi tối ưu một multilayer neural network cho một công việc nào đó, chúng ta cần đi tìm các weight và bias này. Tập hợp các weight và bias lần lượt được ký hiệu là $W$ và $b$.

## 16.3 Activation function–Hàm kích hoạt {#ham-kich-hoat}

Mỗi output của một layer (trừ input layer) được tính dựa vào công thức

$$\mathbf{a}^{(l)} = f^{(l)}(\mathbf{W}^{(l)T}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}) \tag{16.7}$$

Trong đó $f^{(l)}(.)$ là một hàm kích hoạt phi tuyến. Nếu hàm kích hoạt tại một layer là một hàm tuyến tính, layer này và layer tiếp theo có thể rút gọn thành một layer vì *hợp của các hàm tuyến tính là một hàm tuyến tính*.

Hàm kích hoạt thường là một hàm số áp dụng lên *từng phần tử* của ma trận hoặc vector đầu vào, nói cách khác, hàm kích hoạt thường là *element-wise*.[^3]

### 16.3.1 Hàm *sgn* không được sử dụng trong MLP

Hàm sgn chỉ được sử dụng trong perceptron. Trong thực tế, hàm sgn không được sử dụng vì đạo hàm tại hầu hết các điểm bằng 0 (trừ tại điểm 0 không có đạo hàm). Việc đạo hàm bằng 0 này khiến cho các thuật toán dựa trên gradient không hoạt động.

### 16.3.2 Sigmoid và tanh

Hàm *sigmoid* có dạng $\text{sigmoid}(z) = 1/(1 + \exp(-z))$ với đồ thị như trong <FigRef figs="16.5">Hình 16.5a</FigRef>. Nếu đầu vào lớn, hàm số sẽ cho đầu ra gần với 1. Với đầu vào nhỏ (rất âm), hàm số sẽ cho đầu ra gần với 0. Trước đây, hàm kích hoạt này được sử dụng nhiều vì có đạo hàm rất *đẹp*. Những năm gần đây, hàm số này ít khi được sử dụng. Một hàm tương tự thường được sử dụng và mang lại hiệu quả tốt hơn là hàm tanh với $\tanh(z) = \frac{\exp(z) - \exp(-z)}{\exp(z) + \exp(-z)}$. Hàm số này có tính chất đầu ra chạy từ -1 đến 1, khiến cho nó có tính chất zero-centered, thay vì chỉ dương như hàm sigmoid. Gần đây, hàm sigmoid chỉ được sử dụng ở output layer khi yêu cầu của đầu ra là các giá trị nhị phân. Một nhược điểm dễ nhận thấy là khi đầu vào có trị tuyệt đối lớn (rất âm hoặc rất dương), đạo hàm của cả sigmoid và tanh sẽ rất gần với 0. Điều này đồng nghĩa với việc các hệ số tương ứng với unit đang xét sẽ gần như không được cập nhật khi sử dụng công thức cập nhật gradient descent. Thêm nữa, khi khởi tạo các hệ số cho multilayer neural network với hàm kích hoạt sigmoid, chúng ta phải tránh trường hợp đầu vào một hidden layer nào đó quá lớn, vì khi đó đầu ra của hidden layer đó sẽ rất gần với 0 hoặc 1, dẫn đến đạo hàm bằng 0 và gradient descent hoạt động không hiệu quả.

<figure id="fig-16-5">
  <img src="/figures/ch16/fig-16-5.jpg" alt="Hình 16.5 Đồ thị hàm sigmoid và tanh">
  <figcaption><strong>Hình 16.5:</strong> Ví dụ về đồ thị của hàm (a)sigmoid và (b)tanh.</figcaption>
</figure>

### 16.3.3 ReLU

ReLU (Rectified Linear Unit) được sử dụng rộng rãi gần đây vì tính đơn giản của nó. Đồ thị của hàm ReLU được minh họa trên <FigRef figs="16.6">Hình 16.6a</FigRef>. Hàm ReLU có công thức toán học $f(z) = \max(0, z)$ - rất đơn giản, rất lợi về mặt tính toán. Đạo hàm của nó bằng 0 tại các điểm âm, bằng 1 tại các điểm dương. ReLU được chứng minh giúp cho việc huấn luyện các multilayer neural network và deep network (rất nhiều hidden layer) nhanh hơn rất nhiều so với hàm tanh [KSH12]. <FigRef figs="16.6">Hình 16.6b</FigRef> so sánh sự hội tụ của hàm mất mát khi sử dụng hai hàm kích hoạt ReLU và tanh. Sự tăng tốc này được cho là vì ReLU được tính toán gần như tức thời và gradient của nó cũng được tính cực nhanh.

<figure id="fig-16-6">
  <img src="/figures/ch16/fig-16-6.jpg" alt="Hình 16.6 Hàm ReLU và tốc độ hội tụ">
  <figcaption><strong>Hình 16.6:</strong> Hàm ReLU và tốc độ hội tụ khi so sánh với hàm tanh.</figcaption>
</figure>

Mặc dù cũng có nhược điểm đạo hàm bằng 0 với các giá trị đầu vào âm, ReLU được chứng minh bằng thực nghiệm rằng có thể khắc phục việc này bằng việc tăng số hidden unit.[^4] ReLU trở thành hàm kích hoạt đầu tiên chúng ta nên thử khi thiết kế một multilayer neural network. Hầu hết các network đều có hàm kích hoạt là ReLU trong các hidden unit, trừ hàm kích hoạt ở output layer phụ thuộc vào đầu ra thực sự của mỗi bài toán (có thể nhận giá trị âm, hoặc nhị phân, v.v.).

Ngoài ra, các biến thể của ReLU như leaky rectified linear unit (Leaky ReLU), parametric rectified linear unit (PReLU) và randomized leaky rectified linear units (RReLU) [XWCL15] cũng được sử dụng và được báo cáo có kết quả tốt. Trong thực tế, trước khi thiết kế, ta thường không biết chính xác hàm kích hoạt nào sẽ cho kết quả tốt nhất. Tuy nhiên, ta nên bắt đầu bằng ReLU, nếu kết quả chưa khả quan thì có thể thay thế bằng các biến thể của nó và so sánh kết quả.

## 16.4 Backpropagation {#backpropagation}

Phương pháp phổ biến nhất để tối ưu multilayer neural network chính là gradient descent (GD). Để áp dụng GD, chúng ta cần tính được đạo hàm của hàm mất mát theo từng ma trận trọng số $\mathbf{W}^{(l)}$ và vector bias $\mathbf{b}^{(l)}$.

Giả sử $J(W, b, \mathbf{X}, \mathbf{Y})$ là một hàm mất mát của bài toán, trong đó $W, b$ là tập hợp tất cả các ma trận trọng số giữa các layer và vector bias của mỗi layer. $\mathbf{X}, \mathbf{Y}$ là cặp dữ liệu huấn luyện với mỗi cột tương ứng với một điểm dữ liệu. Để có thể áp dụng các phương pháp gradient descent, chúng ta cần tính được các $\nabla_{\mathbf{W}^{(l)}}J; \nabla_{\mathbf{b}^{(l)}}J, \forall l = 1, 2, \dots, L$.

Nhắc lại quá trình feedforward

$$\mathbf{a}^{(0)} = \mathbf{x} \tag{16.8}$$

$$\mathbf{z}^{(l)} = \mathbf{W}^{(l)T}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}, l = 1, 2, \dots, L \tag{16.9}$$

$$\mathbf{a}^{(l)} = f^{(l)}(\mathbf{z}^{(l)}), l = 1, 2, \dots, L \tag{16.10}$$

$$\hat{\mathbf{y}} = \mathbf{a}^{(L)} \tag{16.11}$$

Một ví dụ của hàm mất mát là hàm mean square error (MSE):

$$J(W, b, \mathbf{X}, \mathbf{Y}) = \frac{1}{N}\sum_{n=1}^N \lVert \mathbf{y}_n - \hat{\mathbf{y}}_n \rVert_2^2 = \frac{1}{N}\sum_{n=1}^N \lVert \mathbf{y}_n - \mathbf{a}^{(L)}_n \rVert_2^2 \tag{16.12}$$

với $N$ là số cặp dữ liệu $(\mathbf{x}, \mathbf{y})$ trong tập huấn luyện. Theo các công thức này, việc tính toán trực tiếp các giá trị đạo hàm là cực kỳ phức tạp vì hàm mất mát không phụ thuộc trực tiếp vào các ma trận hệ số và vector bias. Phương pháp phổ biến nhất được dùng có tên là backpropagation giúp tính đạo hàm ngược từ layer cuối cùng đến layer đầu tiên. Layer cuối cùng được tính toán trước vì nó gần gũi hơn với đầu ra dự đoán và hàm mất mát. Việc tính toán đạo hàm của các ma trận hệ số trong các layer trước được thực hiện dựa trên một quy tắc chuỗi quen thuộc cho *đạo hàm của hàm hợp*.

Stochastic gradient descent có thể được sử dụng để tính gradient cho các ma trận trọng số và biases dựa trên một cặp điểm training $\mathbf{x}, \mathbf{y}$. Để cho đơn giản, ta coi $J$ là hàm mất mát nếu chỉ xét cặp điểm này, ở đây $J$ là hàm mất mát bất kỳ, không chỉ hàm MSE như ở trên. Đạo hàm của hàm mất mát theo *chỉ một thành phần* của ma trận trọng số của output layer

$$\frac{\partial J}{\partial w_{ij}^{(L)}} = \frac{\partial J}{\partial z_j^{(L)}} \cdot \frac{\partial z_j^{(L)}}{\partial w_{ij}^{(L)}} = e_j^{(L)} a_i^{(L-1)} \tag{16.13}$$

trong đó $e_j^{(L)} = \frac{\partial J}{\partial z_j^{(L)}}$ thường là một đại lượng *không quá khó* để tính toán và $\frac{\partial z_j^{(L)}}{\partial w_{ij}^{(L)}} = a_i^{(L-1)}$ vì $z_j^{(L)} = \mathbf{w}_j^{(L)T}\mathbf{a}^{(L-1)} + b_j^{(L)}$. Tương tự, đạo hàm của hàm mất mát theo bias của layer cuối cùng là

$$\frac{\partial J}{\partial b_j^{(L)}} = \frac{\partial J}{\partial z_j^{(L)}} \cdot \frac{\partial z_j^{(L)}}{\partial b_j^{(L)}} = e_j^{(L)} \tag{16.14}$$

Với đạo hàm theo hệ số ở các lớp $l$ *thấp hơn*, chúng ta hãy xem <FigRef figs="16.7">Hình 16.7</FigRef>. Ở đây, tại mỗi unit, đầu vào $z$ và đầu ra $a$ được viết riêng để chúng ta tiện theo dõi.

<figure id="fig-16-7">
  <img src="/figures/ch16/fig-16-7.jpg" alt="Hình 16.7 Mô phỏng cách tính backpropagation">
  <figcaption><strong>Hình 16.7:</strong> Mô phỏng cách tính backpropagation. Layer cuối có thể là output layer.</figcaption>
</figure>

Dựa vào <FigRef figs="16.7">Hình 16.7</FigRef>, bằng quy nạp ngược từ cuối, ta có thể tính được

$$\frac{\partial J}{\partial w_{ij}^{(l)}} = \frac{\partial J}{\partial z_j^{(l)}} \cdot \frac{\partial z_j^{(l)}}{\partial w_{ij}^{(l)}} = e_j^{(l)} a_i^{(l-1)} \tag{16.15}$$

với

$$e_j^{(l)} = \frac{\partial J}{\partial z_j^{(l)}} = \frac{\partial J}{\partial a_j^{(l)}} \cdot \frac{\partial a_j^{(l)}}{\partial z_j^{(l)}} \tag{16.16}$$

$$= \left(\sum_{k=1}^{d^{(l+1)}} \frac{\partial J}{\partial z_k^{(l+1)}} \cdot \frac{\partial z_k^{(l+1)}}{\partial a_j^{(l)}}\right) f^{(l)'}(z_j^{(l)}) = \left(\sum_{k=1}^{d^{(l+1)}} e_k^{(l+1)} w_{jk}^{(l+1)}\right) f^{(l)'}(z_j^{(l)}) \tag{16.17}$$

trong đó $\mathbf{e}^{(l+1)} = [e_1^{(l+1)}, e_2^{(l+1)}, \dots, e_{d^{(l+1)}}^{(l+1)}]^T \in \mathbb{R}^{d^{(l+1)} \times 1}$ và $\mathbf{w}_{j:}^{(l+1)}$ được hiểu là *hàng* thứ $j$ của ma trận $\mathbf{W}^{(l+1)}$ (chú ý dấu hai chấm, khi không có dấu này, chúng ta mặc định dùng nó để ký hiệu cho vector *cột*). Dấu $\sum$ tính tổng ở dòng thứ hai trong phép tính trên xuất hiện vì $a_j^{(l)}$ *đóng góp* vào việc tính tất cả các $z_k^{(l+1)}, k = 1, 2, \dots, d^{(l+1)}$. Biểu thức đạo hàm ngoài dấu ngoặc lớn là vì $a_j^{(l)} = f^{(l)}(z_j^{(l)})$. Tới đây, ta có thể thấy rằng việc activation function có đạo hàm đơn giản sẽ có ích rất nhiều trong việc tính toán. Với cách làm tương tự, bạn đọc có thể suy ra

$$\frac{\partial J}{\partial b_j^{(l)}} = e_j^{(l)} \tag{16.18}$$

Nhận thấy rằng trong các công thức trên đây, việc tính các $e_j^{(l)}$ đóng một vai trò quan trọng. Hơn nữa, để tính được giá trị này, ta cần tính được các $e_j^{(l+1)}$. Nói cách khác, ta cần tính *ngược* các giá trị này từ cuối. Cái tên *backpropagation* cũng xuất phát từ việc này.

Việc tính toán các đạo hàm khi sử dụng SGD có thể tóm tắt như sau

<CalloutBox type="note" badge="Algorithm · Thuật toán" title="Thuật toán 16.1: Backpropagation tới wᵢⱼ⁽ˡ⁾, bⱼ⁽ˡ⁾">

1. *Bước feedforward: Với 1 giá trị đầu vào $\mathbf{x}$, tính giá trị đầu ra của network, trong quá trình tính toán, lưu lại các giá trị activation $\mathbf{a}^{(l)}$ tại mỗi layer.*
2. *Với mỗi unit $j$ ở output layer, tính*

$$e_j^{(L)} = \frac{\partial J}{\partial z_j^{(L)}}; \frac{\partial J}{\partial w_{ij}^{(L)}} = a_i^{(L-1)} e_j^{(L)}; \frac{\partial J}{\partial b_j^{(L)}} = e_j^{(L)} \tag{16.19}$$

3. *Với $l = L - 1, L - 2, \dots, 1$, tính:*

$$e_j^{(l)} = (\mathbf{w}_{j:}^{(l+1)} \mathbf{e}^{(l+1)}) f'(z_j^{(l)}) \tag{16.20}$$

4. *Cập nhật đạo hàm cho từng hệ số*

$$\frac{\partial J}{\partial w_{ij}^{(l)}} = a_i^{(l-1)} e_j^{(l)}; \frac{\partial J}{\partial b_j^{(l)}} = e_j^{(l)} \tag{16.21}$$

</CalloutBox>

Phiên bản *vectorization* của thuật toán trên có thể được thực hiện như sau.

<CalloutBox type="note" badge="Algorithm · Thuật toán" title="Thuật toán 16.2: Backpropagation tới W⁽ˡ⁾ và vector bias b⁽ˡ⁾">

1. *Bước feedforward: Với một giá trị đầu vào $\mathbf{x}$, tính giá trị đầu ra của network, trong quá trình tính toán, lưu lại các activation $\mathbf{a}^{(l)}$ tại mỗi layer.*
2. *Với output layer, tính*

$$\mathbf{e}^{(L)} = \nabla_{\mathbf{z}^{(L)}}J \in \mathbb{R}^{d^{(L)}}; \nabla_{\mathbf{W}^{(L)}}J = \mathbf{a}^{(L-1)}\mathbf{e}^{(L)T} \in \mathbb{R}^{d^{(L-1)} \times d^{(L)}}; \nabla_{\mathbf{b}^{(L)}}J = \mathbf{e}^{(L)}$$

3. *Với $l = L - 1, L - 2, \dots, 1$, tính:*

$$\mathbf{e}^{(l)} = (\mathbf{W}^{(l+1)}\mathbf{e}^{(l+1)}) \odot f'(\mathbf{z}^{(l)}) \in \mathbb{R}^{d^{(l)}} \tag{16.22}$$

*trong đó $\odot$ là element-wise product hay Hadamard product tức lấy từng thành phần của hai vector nhân với nhau để được vector kết quả.*

4. *Cập nhật đạo hàm cho các ma trận trọng số và vector bias:*

$$\nabla_{\mathbf{W}^{(l)}}J = \mathbf{a}^{(l-1)}\mathbf{e}^{(l)T} \in \mathbb{R}^{d^{(l-1)} \times d^{(l)}}; \nabla_{\mathbf{b}^{(l)}}J = \mathbf{e}^{(l)} \tag{16.23}$$

</CalloutBox>

Khi làm việc với các phép tính đạo hàm phức tạp, ta luôn cần nhớ hai điều sau.

1. Đạo hàm của một hàm có đầu ra là một số vô hướng theo một vector hoặc ma trận là một đại lượng có cùng chiều với vector hoặc ma trận đó.
2. Để các phép nhân các ma trận, vector thực hiện được, ta cần đảm bảo chiều của chúng phù hợp.

Trong công thức $\nabla_{\mathbf{W}^{(L)}}J = \mathbf{a}^{(L-1)}\mathbf{e}^{(L)T}$, vế trái là một ma trận thuộc $\mathbb{R}^{d^{(L-1)} \times d^{(L)}}$, vậy vế phải cũng phải là một đại lượng có chiều tương tự. Từ đó bạn đọc có thể thấy tại sao vế phải phải là $\mathbf{a}^{(L-1)}\mathbf{e}^{(L)T}$ mà không thể là $\mathbf{a}^{(L-1)}\mathbf{e}^{(L)}$ hay $\mathbf{e}^{(L)}\mathbf{a}^{(L-1)}$.

### 16.4.1 Backpropagation cho batch (mini-batch) gradient descent

Nếu ta muốn thực hiện batch hoặc mini-batch GD thì thế nào? Trong thực tế, mini-batch GD được sử dụng nhiều nhất với các bài toán mà tập huấn luyện lớn. Nếu lượng dữ liệu là nhỏ, batch GD trực tiếp được sử dụng. Khi đó, cặp (input, output) sẽ ở dạng ma trận $(\mathbf{X}, \mathbf{Y})$. Giả sử rằng mỗi lần tính toán, ta lấy $N$ dữ liệu để tính toán. Khi đó, $\mathbf{X} \in \mathbb{R}^{d^{(0)} \times N}, \mathbf{Y} \in \mathbb{R}^{d^{(L)} \times N}$. Với $d = d^{(0)}$ là chiều của dữ liệu đầu vào (không tính bias). Khi đó các activation sau mỗi layer sẽ có dạng $\mathbf{A}^{(l)} \in \mathbb{R}^{d^{(l)} \times N}$. Tương tự, $\mathbf{E}^{(l)} \in \mathbb{R}^{d^{(l)} \times N}$. Và ta cũng có thể suy ra công thức cập nhật như sau.

<CalloutBox type="note" badge="Algorithm · Thuật toán" title="Thuật toán 16.3: Backpropagation tới W⁽ˡ⁾ và bias b⁽ˡ⁾ (mini-batch)">

1. *Bước feedforward: Với toàn bộ dữ liệu (batch) hoặc một nhóm dữ liệu (mini-batch) đầu vào $\mathbf{X}$, tính giá trị đầu ra của network, trong quá trình tính toán, lưu lại các activation $\mathbf{A}^{(l)}$ tại mỗi layer. Mỗi cột của $\mathbf{A}^{(l)}$ tương ứng với một cột của $\mathbf{X}$, tức một điểm dữ liệu đầu vào.*
2. *Với output layer, tính*

$$\mathbf{E}^{(L)} = \nabla_{\mathbf{Z}^{(L)}}J; \nabla_{\mathbf{W}^{(L)}}J = \mathbf{A}^{(L-1)}\mathbf{E}^{(L)T}; \nabla_{\mathbf{b}^{(L)}}J = \sum_{n=1}^N e_n^{(L)} \tag{16.24}$$

3. *Với $l = L - 1, L - 2, \dots, 1$, tính:*

$$\mathbf{E}^{(l)} = (\mathbf{W}^{(l+1)}\mathbf{E}^{(l+1)}) \odot f'(\mathbf{Z}^{(l)}) \tag{16.25}$$

*trong đó $\odot$ là element-wise product hay Hadamard product tức lấy từng thành phần của hai ma trận nhân với nhau để được ma trận kết quả.*

4. *Cập nhật đạo hàm cho ma trận trọng số và vector biases:*

$$\nabla_{\mathbf{W}^{(l)}}J = \mathbf{A}^{(l-1)}\mathbf{E}^{(l)T}; \nabla_{\mathbf{b}^{(l)}}J = \sum_{n=1}^N e_n^{(l)} \tag{16.26}$$

</CalloutBox>

## 16.5 Ví dụ trên Python {#vi-du-python}

Trong mục này, chúng ta sẽ tạo dữ liệu giả trong không gian hai chiều sao cho đường ranh giới giữa các class *không* có dạng tuyến tính. Điều này khiến cho softmax regression không làm việc được. Tuy nhiên, bằng cách thêm một hidden layer, chúng ta sẽ thấy rằng neural network này làm việc rất hiệu quả.

### 16.5.1 Tạo dữ liệu giả

Các điểm dữ liệu giả của ba lớp được tạo và minh hoạ bởi các màu khác nhau trên <FigRef figs="16.8">Hình 16.8a</FigRef>. Ta thấy rõ ràng rằng đường ranh giới giữa các lớp dữ liệu không thể là các đường thẳng. <FigRef figs="16.8">Hình 16.8b</FigRef> là một ví dụ về các đường ranh giới được coi là tốt với hầu hết các điểm dữ liệu nằm đúng vào khu vực có màu nền tương ứng. Các đường biên này được tạo sử dụng multilayer neural network với một hidden layer sử dụng ReLU làm hàm kích hoạt và output layer là một softmax regression như trên <FigRef figs="16.9">Hình 16.9</FigRef>. Chúng ta cùng đi sâu vào xây dựng bộ phân lớp dựa trên dữ liệu huấn luyện này.

<figure id="fig-16-8">
  <img src="/figures/ch16/fig-16-8.jpg" alt="Hình 16.8 Dữ liệu giả hai chiều và ranh giới tốt">
  <figcaption><strong>Hình 16.8:</strong> Dữ liệu giả trong không gian hai chiều và ví dụ về các ranh giới tốt.</figcaption>
</figure>

<figure id="fig-16-9">
  <img src="/figures/ch16/fig-16-9.jpg" alt="Hình 16.9 Multilayer neural network với ReLU và softmax regression">
  <figcaption><strong>Hình 16.9:</strong> Multilayer neural network với input layer có hai unit (bias đã được ẩn), một hidden layer với hàm kích hoạt ReLU (có thể có số lượng hidden unit tuỳ ý), và output layer là một softmax regression với ba phần tử đại diện cho ba lớp dữ liệu.</figcaption>
</figure>

Nhắc lại hàm ReLU $f(z) = \max(z, 0)$, với đạo hàm

$$f'(z) = \begin{cases} 0 & \text{nếu } z \leq 0 \\ 1 & \text{o.w} \end{cases} \tag{16.27}$$

Vì lượng dữ liệu huấn luyện là nhỏ với 100 điểm cho mỗi lớp, ta có thể dùng batch GD để cập nhật các ma trận hệ số và vector bias. Trước hết, ta cần tính đạo hàm của hàm mất mát theo các ma trận và vector này bằng cách áp dụng backpropagation.

### 16.5.2 Tính toán Feedforward

Giả sử các cặp dữ liệu huấn luyện là $(\mathbf{x}_i, \mathbf{y}_i)$ với $\mathbf{y}_i$ là một vector ở dạng one-hot. Các điểm dữ liệu này xếp cạnh nhau tạo thành các ma trận đầu vào $\mathbf{X}$ và ma trận đầu ra $\mathbf{Y}$. Bước feedforward của neural network này được thực hiện như sau.

$$\mathbf{Z}^{(1)} = \mathbf{W}^{(1)T}\mathbf{X} + \mathbf{B}^{(1)} \tag{16.28}$$

$$\mathbf{A}^{(1)} = \max(\mathbf{Z}^{(1)}, 0) \tag{16.29}$$

$$\mathbf{Z}^{(2)} = \mathbf{W}^{(2)T}\mathbf{A}^{(1)} + \mathbf{B}^{(2)} \tag{16.30}$$

$$\hat{\mathbf{Y}} = \mathbf{A}^{(2)} = \text{softmax}(\mathbf{Z}^{(2)}) \tag{16.31}$$

Trong đó $\mathbf{B}^{(1)}, \mathbf{B}^{(2)}$ là các ma trận bias với tất cả các cột bằng nhau và lần lượt bằng $\mathbf{b}^{(1)}$ và $\mathbf{b}^{(2)}$[^5]. Hàm mất mát được tính dựa trên hàm cross-entropy

$$J \triangleq J(W, b; \mathbf{X}, \mathbf{Y}) = -\frac{1}{N}\sum_{i=1}^N \sum_{j=1}^C y_{ji} \log(\hat{y}_{ji}) \tag{16.32}$$

### 16.5.3 Tính toán Backpropagation

Áp dụng Thuật toán 16.3, ta có

$$\mathbf{E}^{(2)} = \nabla_{\mathbf{Z}^{(2)}}J = \frac{1}{N}(\mathbf{A}^{(2)} - \mathbf{Y}) \tag{16.33}$$

$$\nabla_{\mathbf{W}^{(2)}}J = \mathbf{A}^{(1)}\mathbf{E}^{(2)T}; \nabla_{\mathbf{b}^{(2)}}J = \sum_{n=1}^N e_n^{(2)} \tag{16.34}$$

$$\mathbf{E}^{(1)} = (\mathbf{W}^{(2)}\mathbf{E}^{(2)}) \odot f'(\mathbf{Z}^{(1)}) \tag{16.35}$$

$$\nabla_{\mathbf{W}^{(1)}}J = \mathbf{A}^{(0)}\mathbf{E}^{(1)T} = \mathbf{X}\mathbf{E}^{(1)T}; \nabla_{\mathbf{b}^{(1)}}J = \sum_{n=1}^N e_n^{(1)} \tag{16.36}$$

Các công thức toán học phức tạp này sẽ được lập trình một cách đơn giản hơn trên numpy.

### 16.5.4 Triển khai thuật toán trên numpy

Trước hết, ta viết lại hàm softmax và cross-entropy. Sau đó viết các hàm khởi tạo và dự đoán nhãn của các điểm dữ liệu.

```python
def softmax_stable(Z):
    """
    Compute softmax values for each sets of scores in Z.
    each ROW of Z is a set of scores.
    """
    e_Z = np.exp(Z - np.max(Z, axis = 1, keepdims = True))
    A = e_Z / e_Z.sum(axis = 1, keepdims = True)
    return A
def crossentropy_loss(Yhat, y):
    """
    Yhat: a numpy array of shape (Npoints, nClasses) -- predicted output
    y: a numpy array of shape (Npoints) -- ground truth.
    NOTE: We don't need to use the one-hot vector here since most of elements
    are zeros. When programming in numpy, in each row of Yhat, we need to access
    to the corresponding index only.
    """
    id0 = range(Yhat.shape[0])
    return -np.mean(np.log(Yhat[id0, y]))
def mlp_init(d0, d1, d2):
    """
    Initialize W1, b1, W2, b2
    d0: dimension of input data
    d1: number of hidden unit
    d2: number of output unit = number of classes
    """
    W1 = 0.01*np.random.randn(d0, d1)
    b1 = np.zeros(d1)
    W2 = 0.01*np.random.randn(d1, d2)
    b2 = np.zeros(d2)
    return (W1, b1, W2, b2)
def mlp_predict(X, W1, b1, W2, b2):
    """
    Suppose that the network has been trained, predict class of new points.
    X: data matrix, each ROW is one data point.
    W1, b1, W2, b2: learned weight matrices and biases
    """
    Z1 = X.dot(W1) + b1 # shape (N, d1)
    A1 = np.maximum(Z1, 0) # shape (N, d1)
    Z2 = A1.dot(W2) + b2 # shape (N, d2)
    return np.argmax(Z2, axis=1)
```

Tiếp theo là hàm chính huấn luyện softmax regression.

```python
def mlp_fit(X, y, W1, b1, W2, b2, eta):
    loss_hist = []
    for i in xrange(20000): # number of epoches
        # feedforward
        Z1 = X.dot(W1) + b1 # shape (N, d1)
        A1 = np.maximum(Z1, 0) # shape (N, d1)
        Z2 = A1.dot(W2) + b2 # shape (N, d2)
        Yhat = softmax_stable(Z2) # shape (N, d2)
        if i %1000 == 0: # print loss after each 1000 iterations
            loss = crossentropy_loss(Yhat, y)
            print("iter %d, loss: %f" %(i, loss))
            loss_hist.append(loss)
        # back propagation
        id0 = range(Yhat.shape[0])
        Yhat[id0, y] -=1
        E2 = Yhat/N # shape (N, d2)
        dW2 = np.dot(A1.T, E2) # shape (d1, d2)
        db2 = np.sum(E2, axis = 0) # shape (d2,)
        E1 = np.dot(E2, W2.T) # shape (N, d1)
        E1[Z1 <= 0] = 0      # gradient of ReLU, shape (N, d1)
        dW1 = np.dot(X.T, E1)       # shape (d0, d1)
        db1 = np.sum(E1, axis = 0) # shape (d1,)
        # Gradient Descent update
        W1 += -eta*dW1
        b1 += -eta*db1
        W2 += -eta*dW2
        b2 += -eta*db2
    return (W1, b1, W2, b2, loss_hist)
```

Sau khi đã hoàn thành các hàm chính của multilayer neural network này, chúng ta đưa dữ liệu vào, xác định số hidden unit, và huấn luyện network.

```python
# suppose X, y are training input and output, respectively
d0 = 2 # data dimension
d1 = h = 100 # number of hidden units
d2 = C = 3 # number of classes
eta = 1 # learning rate
(W1, b1, W2, b2) = mlp_init(d0, d1, d2)
(W1, b1, W2, b2, loss_hist) =mlp_fit(X, y, W1, b1, W2, b2, eta)
y_pred = mlp_predict(X, W1, b1, W2, b2)
acc = 100*np.mean(y_pred == y)
print('training accuracy: %.2f %%' % acc)
```

*Kết quả:*

```text
iter 0, loss: 1.098628
iter 2000, loss: 0.030014
iter 4000, loss: 0.021071
iter 6000, loss: 0.018158
iter 8000, loss: 0.016914
training accuracy: 99.33 %
```

Ta có thể thấy rằng hàm mất mát giảm dần và hội tụ. Kết quả phân lớp trên tập huấn luyện rất tốt, chỉ một vài điểm bị phân lớp lỗi, nhiều khả năng chúng nằm ở khu vực trung tâm. Với chỉ một hidden layer, network đã thực hiện công việc gần như hoàn hảo.

Bằng cách thay đổi số lượng hidden unit (biến `d1`) và huấn luyện lại các network, minh hoạ ranh giới giữa các lớp dữ liệu, chúng ta thu được các kết quả như trên <FigRef figs="16.10">Hình 16.10</FigRef>. Khi chỉ có hai hidden unit, các đường ranh giới vẫn gần như đường thẳng, kết quả là có tới 35% số điểm dữ liệu trong tập huấn luyện bị phân lớp lỗi. Khi số lượng hidden unit là 5, độ chính xác được cải thiện thêm khoảng 20%, tuy nhiên, các đường ranh giới vẫn chưa thực sự tốt. Thậm chí lớp đỏ và lam còn bị chia cắt một cách không tự nhiên. Nếu tiếp tục tăng số lượng hidden unit, ta thấy rằng các đường ranh giới tương đối hoàn hảo.

<figure id="fig-16-10">
  <img src="/figures/ch16/fig-16-10.jpg" alt="Hình 16.10 Kết quả với số hidden unit khác nhau">
  <figcaption><strong>Hình 16.10:</strong> Kết quả với số lượng units trong hidden layer là khác nhau.</figcaption>
</figure>

Có thể chứng minh được rằng với một hàm số liên tục bất kỳ $f(x)$ và một số $\varepsilon > 0$, luôn luôn tồn tại một neural network với đầu ra có dạng $g(x)$ với một hidden layer (với số hidden unit đủ lớn và hàm kích hoạt phi tuyến phù hợp) sao cho với mọi $x$, $|f(x) - g(x)| < \varepsilon$. Nói cách khác, neural network có khả năng xấp xỉ hầu hết các hàm liên tục [Cyb89].

Trên thực tế, việc tìm ra số lượng hidden unit và hàm kích hoạt nói trên hầu như bất khả thi. Thay vào đó, thực nghiệm chứng minh rằng neural network với nhiều hidden layer kết hợp với các hàm kích hoạt đơn giản, ví dụ ReLU, có khả năng xấp xỉ dữ liệu tốt hơn. Tuy nhiên, khi số lượng hidden layer lớn lên, số lượng hệ số cần tối ưu cũng lớn lên và mô hình sẽ trở nên phức tạp. Sự phức tạp này ảnh hưởng tới hai khía cạnh. Thứ nhất, tốc độ tính toán sẽ bị chậm đi rất nhiều. Thứ hai, nếu mô hình quá phức tạp, nó có thể biểu diễn rất tốt dữ liệu huấn luyện, nhưng có thể không biểu diễn tốt dữ liệu kiểm thử. Đây chính là hiện tượng overfitting.

Vậy có các kỹ thuật nào giúp tránh overfitting cho multilayer neural network? Ngoài kỹ thuật cross-validation, chúng ta quan tâm hơn tới các phương pháp regularization. Các neural network với regularization được gọi là *regularized neural network*. Kỹ thuật phổ biến nhất được dùng để tránh overfitting là *weight decay*.

## 16.6 Tránh overfitting cho neural network bằng weight decay {#tranh-overfitting}

Với weight decay, hàm mất mát sẽ được cộng thêm một đại lượng regularization có dạng

$$\lambda R(W) = \lambda \sum_{l=1}^L \lVert \mathbf{W}^{(l)} \rVert_F^2$$

tức tổng bình phương Frobenius norm của tất cả các ma trận hệ số. Chú ý rằng khi làm việc với multilayer neural network, bias hiếm khi được *regularized*. Đây cũng là lý do vì sao ta nên tách rời ma trận hệ số và vector bias khi làm việc với multilayer neural network. Việc tối thiểu hàm mất mát mới (với số hạng regularization) sẽ khiến cho các thành phần của các ma trận hệ số $\mathbf{W}^{(l)}$ không quá lớn, thậm chí nhiều thành phần sẽ gần với không. Điều này khiến cho việc có nhiều hidden unit vẫn an toàn vì nhiều trong số chúng gần với không.

Tiếp theo, chúng ta sẽ làm một ví dụ nữa trong không gian hai chiều. Lần này, chúng ta sẽ sử dụng thư viện scikit-learn.

```python
from __future__ import print_function
import numpy as np
from sklearn.neural_network import MLPClassifier
means = [[-1, -1], [1, -1], [0, 1]]
cov = [[1, 0], [0, 1]]
N = 20
X0 = np.random.multivariate_normal(means[0], cov, N)
X1 = np.random.multivariate_normal(means[1], cov, N)
X2 = np.random.multivariate_normal(means[2], cov, N)
X = np.concatenate((X0, X1, X2), axis = 0)
y = np.asarray([0]*N + [1]*N + [2]*N)
alpha = 1e-1 # regularization parameter
clf = MLPClassifier(solver='lbfgs', alpha=alpha, hidden_layer_sizes=(100))
clf.fit(X, y)
y_pred = clf.predict(X)
acc = 100*np.mean(y_pred == y)
print('training accuracy: %.2f %%' % acc)
```

*Kết quả:*

```text
training accuracy: 100.00 %
```

Trong đoạn code trên, thuộc tính `alpha` chính là tham số regularization $\lambda$. `alpha` càng lớn sẽ khiến các thành phần trong các ma trận hệ số càng nhỏ. Thuộc tính `hidden_layer_sizes` chính là số lượng hidden unit trong mỗi hidden layer. Nếu có nhiều hidden layer, chẳng hạn hai với số lượng hidden unit lần lượt là 10 và 100, ta cần khai báo `hidden_layer_sizes=(10, 100)`. <FigRef figs="16.11">Hình 16.11</FigRef> minh hoạ ranh giới giữa các lớp tìm được với các giá trị `alpha` khác nhau, tức mức độ regularization khác nhau. Khi `alpha` nhỏ cỡ 0.01, các ranh giới tìm được trông không được tự nhiên và vùng xác định lớp màu lục không được liên tục. Mặc dù độ chính xác trên tập huấn luyện này là 100%, ta có thể quan sát thấy rằng overfitting đã xảy ra. Với `alpha = 0.1`, kết quả cho thấy lãnh thổ của các lớp đã liên tục, nhưng overfitting vẫn xảy ra. Khi `alpha` cao hơn, độ chính xác đã giảm xuống nhưng các đường ranh giới tự nhiên hơn. Bạn đọc có thể thay đổi các giá trị `alpha` trong source code (<https://goo.gl/czxrSf>) và quan sát các hiện tượng xảy ra. Đặc biệt, khi `alpha = 100`, độ chính xác còn 33.33%. Tại sao lại như vậy? Hy vọng bạn đọc có thể tự trả lời được.

<figure id="fig-16-11">
  <img src="/figures/ch16/fig-16-11.jpg" alt="Hình 16.11 Kết quả với các giá trị alpha khác nhau">
  <figcaption><strong>Hình 16.11:</strong> Kết quả với các giá trị alpha khác nhau.</figcaption>
</figure>

## 16.7 Đọc thêm {#doc-them}

1. *Neural Networks: Setting up the Architecture*, Andrej Karpathy (<https://goo.gl/rfzCVK>).
2. *Neural Networks, Case study*, Andrej Karpathy (<https://goo.gl/3ihCxL>).
3. *Lecture Notes on Sparse Autoencoders*, Andrew Ng (<https://goo.gl/yTgtLe>).
4. *Yes you should understand backprop* (<https://goo.gl/8B3h1b>).
5. *Backpropagation, Intuitions*, Andrej Karpathy (<https://goo.gl/fjHzNV>).
6. *How the backpropagation algorithm works*, Michael Nielsen (<https://goo.gl/mwz2kU>).

[^1]: đầu ra bằng 1 (true) nếu và chỉ nếu hai đầu vào logic khác nhau.
[^2]: Geoffrey Hinton, *phù thủy Deep Learning*, từng thừa nhận trong khoá học “Neural Networks for Machine Learning” (<https://goo.gl/UfdT1t>) rằng “Multilayer Neural Networks should never have been called Multilayer Perceptron. It is partly my fault, and I’m sorry.”.
[^3]: Hàm softmax không phải là một hàm *element-wise* vì nó sử dụng mọi thành phần của vector đầu vào.
[^4]: *Neural Networks and Deep Learning – Activation function* (<https://goo.gl/QGjKmU>).
[^5]: Ta cần xếp các vector bias giống nhau để tạo thành các ma trận bias vì trong toán học, không có định nghĩa tổng của một ma trận và một vector. Khi lập trình, việc này là khả thi.
