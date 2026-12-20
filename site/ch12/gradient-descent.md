---
title: "Chương 12: Gradient descent"
description: "Chương 12: Gradient descent — GD cho hàm một biến và nhiều biến, momentum, Nesterov accelerated gradient, stochastic và mini-batch GD, điều kiện dừng."
---

# Chương 12: Gradient descent

## 12.1 Giới thiệu {#gioi-thieu}

<FigRef figs="12.1">Hình 12.1</FigRef> mô tả sự biến thiên của hàm số $f(x) = \frac{1}{2}(x - 1)^2 - 2$.

Điểm màu xanh lục là một điểm *cực tiểu* (*local minimum*), và cũng là điểm làm cho hàm số đạt giá trị nhỏ nhất (*global minimum*).

Global minimum là một trường hợp đặc biệt của local minimum.

Giả sử ta đang quan tâm đến một hàm số một biến có đạo hàm mọi nơi.

Cùng ôn lại một vài điểm cơ bản:

1. Điểm local minimum $x^*$ của hàm số là điểm có đạo hàm $f'(x^*)$ bằng không. Hơn thế nữa, trong lân cận của nó, đạo hàm của các điểm phía bên trái $x^*$ là không dương, đạo hàm của các điểm phía bên phải $x^*$ là không âm.
2. Đường tiếp tuyến với đồ thị hàm số đó tại một điểm bất kỳ có hệ số góc chính bằng đạo hàm của hàm số tại điểm đó.

Trong <FigRef figs="12.1">Hình 12.1</FigRef>, các điểm bên trái của điểm local minimum màu xanh lục có đạo hàm âm, các điểm bên phải có đạo hàm dương.

Và đối với hàm số này, càng xa về phía trái của điểm local minimum thì đạo hàm càng âm, càng xa về phía phải thì đạo hàm càng dương.

Trong machine learning nói riêng và toán tối ưu nói chung, chúng ta thường xuyên phải tìm các giá trị lớn nhất hoặc nhỏ nhất của một hàm số.

Nếu chỉ xét riêng các hàm khả vi liên tục, việc giải phương trình đạo hàm bằng không thường rất phức tạp hoặc có thể ra vô số nghiệm.

Thay vào đó, người ta thường cố gắng tìm các điểm local minimum, và ở một mức độ nào đó, coi đó là một nghiệm cần tìm của bài toán.

Các điểm local minimum là nghiệm của phương trình đạo hàm bằng không (ta vẫn đang giả sử rằng các hàm này liên tục và khả vi).

Nếu bằng một cách nào đó có thể tìm được toàn bộ (hữu hạn) các điểm cực tiểu, ta chỉ cần thay từng điểm local minimum đó vào hàm số rồi tìm điểm làm cho hàm có giá trị nhỏ nhất.

Tuy nhiên, trong hầu hết các trường hợp, việc giải phương trình đạo hàm bằng không là bất khả thi.

Nguyên nhân có thể đến từ sự phức tạp của dạng của đạo hàm, từ việc các điểm dữ liệu có số chiều lớn, hoặc từ việc có quá nhiều điểm dữ liệu.

Thực tế cho thấy, trong nhiều bài toán machine learning, các nghiệm local minimum thường đã cho kết quả tốt, đặc biệt là trong neural networks.

<figure id="fig-12-1">
  <img src="/figures/ch12/fig-12-1.jpg" alt="Hình 12.1 Khảo sát sự biến thiên của đa thức bậc hai">
  <figcaption><strong>Hình 12.1:</strong> Khảo sát sự biến thiên của một đa thức bậc hai.</figcaption>
</figure>

Hướng tiếp cận phổ biến nhất để giải quyết các bài toán tối ưu là xuất phát từ một điểm được coi là *gần* với nghiệm của bài toán, sau đó dùng một phép toán lặp để *tiến dần* đến điểm cần tìm, tức đến khi đạo hàm gần với không.

Gradient descent (GD) và các biến thể của nó là một trong những phương pháp được dùng nhiều nhất.

## 12.2 GD cho hàm một biến {#gd-mot-bien}

Xét các hàm số một biến $f : \mathbb{R} \to \mathbb{R}$.

Quay trở lại <FigRef figs="12.1">Hình 12.1</FigRef> và một vài quan sát đã nêu.

Giả sử $x_t$ là điểm tìm được sau vòng lặp thứ $t$.

Ta cần tìm một thuật toán để đưa $x_t$ về càng gần $x^*$ càng tốt.

Có hai quan sát sau đây:

1. Nếu đạo hàm của hàm số tại $x_t$ là dương ($f'(x_t) > 0$) thì $x_t$ nằm về bên phải so với $x^*$, và ngược lại. Để điểm tiếp theo $x_{t+1}$ gần với $x^*$ hơn, chúng ta cần di chuyển $x_t$ về phía bên trái, tức về phía *âm*. Nói cách khác, **ta cần di chuyển ngược dấu với đạo hàm:**

$$x_{t+1} = x_t + \Delta \tag{12.1}$$

Trong đó $\Delta$ là một đại lượng ngược dấu với đạo hàm $f'(x_t)$.

2. $x_t$ càng xa $x^*$ về phía bên phải thì $f'(x_t)$ càng lớn hơn 0 (và ngược lại). Vậy, lượng di chuyển $\Delta$, một cách tự nhiên nhất, là tỉ lệ thuận với $-f'(x_t)$.

Hai nhận xét phía trên cho chúng ta một cách cập nhật đơn giản là

$$x_{t+1} = x_t - \eta f'(x_t) \tag{12.2}$$

Trong đó $\eta$ là một số dương được gọi là *tốc độ học* (*learning rate*).

Dấu trừ thể hiện việc chúng ta phải *đi ngược* với đạo hàm[^1].

Các quan sát đơn giản phía trên, mặc dù không phải đúng trong tất cả các trường hợp, là nền tảng cho rất nhiều phương pháp tối ưu.

### 12.2.1 Ví dụ đơn giản với Python

Xét hàm số $f(x) = x^2 + 5\sin(x)$ với đạo hàm $f'(x) = 2x + 5\cos(x)$.

Giả sử bắt đầu từ một điểm $x_0$ nào đó, tại vòng lặp thứ $t$, chúng ta sẽ cập nhật như sau:

$$x_{t+1} = x_t - \eta(2x_t + 5\cos(x_t)) \tag{12.3}$$

Khi thực hiện trên Python, ta cần viết các hàm số[^2]:

1. `grad` để tính đạo hàm.
2. `cost` để tính giá trị của hàm số. Hàm này không sử dụng trong thuật toán nhưng thường được dùng để kiểm tra việc tính đạo hàm có đúng không hoặc để xem giá trị của hàm số có giảm theo mỗi vòng lặp hay không.
3. `myGD1` là phần chính thực hiện thuật toán GD nêu phía trên. Đầu vào của hàm số này là learning rate và điểm xuất phát. Thuật toán dừng lại khi đạo hàm có độ lớn đủ nhỏ.

```python
def grad(x):
    return 2*x + 5*np.cos(x)

def cost(x):
    return x**2 + 5*np.sin(x)

def myGD1(x0, eta):
    x = [x0]
    for it in range(100):
        x_new = x[-1] - eta*grad(x[-1])
        if abs(grad(x_new)) < 1e-3: # just a small number
            break
        x.append(x_new)
    return (x, it)
```

**Điểm xuất phát khác nhau**

Sau khi đã có các hàm cần thiết, chúng ta thử tìm nghiệm với các điểm khởi tạo khác nhau là $x_0 = -5$ và $x_0 = 5$, với cùng learning rate $\eta = 0.1$.

```python
(x1, it1) = myGD1(-5, .1)
(x2, it2) = myGD1(5, .1)
print('Solution x1 = %f, cost = %f, after %d iterations'%(x1[-1], cost(x1[-1]), it1))
print('Solution x2 = %f, cost = %f, after %d iterations'%(x2[-1], cost(x2[-1]), it2))
```

Kết quả:

```text
Solution x1 = -1.110667, cost = -3.246394, after 11 iterations
Solution x2 = -1.110341, cost = -3.246394, after 29 iterations
```

Vậy là với các điểm xuất phát khác nhau, thuật toán tìm được nghiệm gần giống nhau, mặc dù với tốc độ hội tụ khác nhau.

<FigRef figs="12.2">Hình 12.2</FigRef> và <FigRef figs="12.3">Hình 12.3</FigRef> thể hiện vị trí của nghiệm và đạo hàm qua các vòng lặp với cùng learning rate $\eta = .1$ nhưng điểm khởi tạo khác nhau tại $-5$ và $5$.

<FigRef figs="12.2">Hình 12.2</FigRef> tương ứng với $x_0 = -5$, cho thấy nghiệm hội tụ nhanh hơn, vì điểm ban đầu $x_0$ gần với nghiệm $x^* \approx -1$ hơn.

Hơn nữa, *đường đi* tới nghiệm khá suôn sẻ với đạo hàm luôn âm và càng gần nghiệm thì đạo hàm càng nhỏ.

<figure id="fig-12-2">
  <img src="/figures/ch12/fig-12-2.jpg" alt="Hình 12.2 Nghiệm qua các vòng lặp với x0 bằng -5">
  <figcaption><strong>Hình 12.2:</strong> Nghiệm tìm được qua các vòng lặp với x₀ = -5, η = 0.1</figcaption>
</figure>

Trong <FigRef figs="12.3">Hình 12.3</FigRef> tương ứng với $x_0 = 5$, *đường đi* của nghiệm có chứa một khu vực có đạo hàm khá nhỏ gần điểm có hoành độ bằng 2.5.

Điều này khiến cho thuật toán *la cà* ở đây khá lâu.

Khi vượt qua được điểm này thì mọi việc diễn ra rất tốt đẹp.

Các điểm không phải là điểm cực tiểu nhưng có đạo hàm gần bằng không rất dễ gây ra hiện tượng nghiệm bị *bẫy* (*trapped*) tại đây vì đạo hàm nhỏ khiến nó không thay đổi nhiều ở vòng lặp tiếp theo.

Chúng ta sẽ thấy một kỹ thuật khác giúp *thoát* được những chiếc bẫy này.

<figure id="fig-12-3">
  <img src="/figures/ch12/fig-12-3.jpg" alt="Hình 12.3 Nghiệm qua các vòng lặp với x0 bằng 5">
  <figcaption><strong>Hình 12.3:</strong> Nghiệm tìm được qua các vòng lặp với x₀ = 5, η = 0.1</figcaption>
</figure>

**Learning rate khác nhau**

Tốc độ hội tụ của GD không những phụ thuộc vào điểm xuất phát mà còn phụ thuộc vào *learning rate*.

<FigRef figs="12.4">Hình 12.4</FigRef> và <FigRef figs="12.5">Hình 12.5</FigRef> thể hiện vị trí của nghiệm qua các vòng lặp với cùng điểm khởi tạo $x_0 = -5$ nhưng learning rate khác nhau.

Ta quan sát thấy hai điều:

1. Với *learning rate* nhỏ $\eta = 0.01$ (<FigRef figs="12.4">Hình 12.4</FigRef>), tốc độ hội tụ rất chậm. Trong ví dụ này ta chọn tối đa 100 vòng lặp nên thuật toán dừng lại trước khi tới *đích*, mặc dù đã rất gần.
2. Với *learning rate* lớn $\eta = 0.5$ (<FigRef figs="12.5">Hình 12.5</FigRef>), thuật toán tiến rất nhanh tới gần *đích* sau vài vòng lặp. Tuy nhiên, thuật toán không hội tụ được vì sự thay đổi vị trí của nghiệm sau mỗi vòng lặp là quá lớn, khiến nó cứ *quẩn quanh* ở đích mà vẫn không tới được đích.

<figure id="fig-12-4">
  <img src="/figures/ch12/fig-12-4.jpg" alt="Hình 12.4 Nghiệm với learning rate nhỏ">
  <figcaption><strong>Hình 12.4:</strong> Nghiệm tìm được qua các vòng lặp với điểm xuất phát x₀ = -5, learning rate η = 0.01.</figcaption>
</figure>

<figure id="fig-12-5">
  <img src="/figures/ch12/fig-12-5.jpg" alt="Hình 12.5 Nghiệm với learning rate lớn">
  <figcaption><strong>Hình 12.5:</strong> Nghiệm tìm được qua các vòng lặp với x₀ = -5, η = 0.5</figcaption>
</figure>

Trong thực tế, khi việc tính toán trở nên phức tạp, *learning rate* quá thấp sẽ ảnh hưởng tới tốc độ của thuật toán rất nhiều, thậm chí không bao giờ tới được đích.

Việc lựa chọn *learning rate* rất quan trọng.

Việc này phụ thuộc nhiều vào từng bài toán và phải làm một vài thí nghiệm để chọn ra giá trị tốt nhất.

Ngoài ra, tùy vào một số bài toán, GD có thể làm việc hiệu quả hơn bằng cách chọn ra *learning rate* phù hợp hoặc chọn *learning rate* khác nhau ở mỗi vòng lặp, thường là *giảm dần*.

## 12.3 GD cho hàm nhiều biến {#gd-nhieu-bien}

Giả sử ta cần tìm global minimum cho hàm $f(\theta)$ trong đó $\theta$ là tập hợp các tham số cần tối ưu.

Đạo hàm của hàm số đó tại một điểm $\theta$ bất kỳ được ký hiệu là $\nabla_\theta f(\theta)$.

Tương tự như hàm một biến, thuật toán GD cho hàm nhiều biến cũng bắt đầu bằng một điểm dự đoán $\theta_0$, sau đó, ở vòng lặp thứ $t$, quy tắc cập nhật là

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta f(\theta_t) \tag{12.4}$$

Hoặc viết dưới dạng đơn giản hơn: $\theta \gets \theta - \eta \nabla_\theta f(\theta)$.

**Quay lại với bài toán linear regression**

Trong mục này, chúng ta quay lại với bài toán linear regression và thử tối ưu hàm mất mát của nó bằng thuật toán GD.

Nhắc lại hàm mất mát của linear regression và đạo hàm theo $\mathbf{w}$ lần lượt là

$$\mathcal{L}(\mathbf{w}) = \frac{1}{2N}\|\mathbf{y} - \mathbf{X}^T\mathbf{w}\|_2^2; \quad \nabla_{\mathbf{w}}\mathcal{L}(\mathbf{w}) = \frac{1}{N}\mathbf{X}(\mathbf{X}^T\mathbf{w} - \mathbf{y}) \tag{12.5}$$

**Sau đây là ví dụ trên Python và một vài lưu ý khi lập trình**

Trước hết, chúng ta tạo 1000 điểm dữ liệu được chọn *gần* với đường thẳng $y = 4 + 3x$:

```python
from sklearn.linear_model import LinearRegression
X = np.random.rand(1000)
y = 4 + 3 * X + .5*np.random.randn(1000) # noise added
model = LinearRegression()
model.fit(X.reshape(-1, 1), y.reshape(-1, 1))
w, b = model.coef_[0][0], model.intercept_[0]
sol_sklearn = np.array([b, w])
print(sol_sklearn)
```

Kết quả:

```text
Solution found by sklearn: [ 3.94323245  3.12067542]
```

Các điểm dữ liệu và đường thẳng tìm được bằng linear regression có phương trình $y \approx 3.94 + 3.12x$ được minh họa trong <FigRef figs="12.6">Hình 12.6</FigRef>.

Nghiệm tìm được rất gần với mong đợi.

<figure id="fig-12-6">
  <img src="/figures/ch12/fig-12-6.jpg" alt="Hình 12.6 Nghiệm linear regression bằng scikit-learn">
  <figcaption><strong>Hình 12.6:</strong> Nghiệm của bài toán linear regression (đường thẳng màu vàng) tìm được bằng thư viện scikit-learn.</figcaption>
</figure>

Tiếp theo, ta sẽ thực hiện tìm nghiệm của linear regression sử dụng GD.

Ta cần viết hàm mất mát và đạo hàm theo $\mathbf{w}$.

Chú ý rằng ở đây $\mathbf{w}$ đã bao gồm cả bias.

```python
def grad(w):
    N = Xbar.shape[0]
    return 1/N * Xbar.T.dot(Xbar.dot(w)  - y)

def cost(w):
    N = Xbar.shape[0]
    return .5/N*np.linalg.norm(y - Xbar.dot(w))**2
```

Với các hàm phức tạp, khi tính xong đạo hàm chúng ta cần kiểm tra đạo hàm thông qua numerical gradient (xem Mục 2.6).

Trường hợp này tương đối đơn giản, việc kiểm tra đạo hàm xin dành lại cho bạn đọc.

Dưới đây là thuật toán GD cho bài toán.

```python
def myGD(w_init, grad, eta):
    w = [w_init]
    for it in range(100):
        w_new = w[-1] - eta*grad(w[-1])
        if np.linalg.norm(grad(w_new))/len(w_new) < 1e-3:
            break
        w.append(w_new)
    return (w, it)

one = np.ones((X.shape[0],1))
Xbar = np.concatenate((one, X.reshape(-1, 1)), axis = 1)
w_init = np.array([[2], [1]])
(w1, it1) = myGD(w_init, grad, 1)
print('Sol found by GD: w = ', w1[-1].T, ',\nafter %d iterations.' %(it1+1))
```

Kết quả:

```text
Sol found by GD: w =  [ 3.99026984  2.98702942] ,
after 49 iterations.
```

Sau 49 vòng lặp, thuật toán đã hội tụ với một nghiệm khá gần với nghiệm tìm được theo sklearn.

<FigRef figs="12.7">Hình 12.7</FigRef> mô tả đường đi của nghiệm với cùng điểm khởi tạo nhưng với learning rate khác nhau.

Các điểm màu lam là các điểm xuất phát.

Các điểm màu lục là nghiệm tìm được bằng thư viện scikit-learn.

Các điểm màu đỏ là nghiệm qua các vòng lặp trung gian.

Ta thấy rằng khi `eta` = 1, thuật toán hội tụ tới (rất gần) nghiệm theo thư viện sau 49 vòng lặp.

Với learning rate nhỏ hơn, $\eta = 0.1$, sau hơn 100 vòng lặp, nghiệm vẫn còn cách xa đích.

Như vậy, việc chọn learning rate hợp lý là rất quan trọng.

Ở đây, chúng ta cùng làm quen với một khái niệm quan trọng: *đường đồng mức* (*level sets*).

Ta thường gặp khái niệm *đường đồng mức* trong các bản đồ tự nhiên.

Các điểm có cùng độ cao so với mực nước biển thường được nối với nhau.

Với các ngọn núi, đường đồng mức thường là các đường kín bao quanh đỉnh núi.

Khái niệm tương tự cũng được sử dụng trong tối ưu.

*Đường đồng mức* hay *level sets* của một hàm số là tập hợp các điểm làm cho hàm số có cùng giá trị.

Tưởng tượng một hàm số với hai biến, đồ thị của nó là một *bề mặt* (*surface*) trong không gian ba chiều.

Đường đồng mức có thể được xác định bằng cách *cắt* bề mặt này bằng một mặt phẳng song song với đáy và lấy giao điểm của chúng.

Với dữ liệu hai chiều, hàm mất mát của linear regression là một hàm bậc hai của hai thành phần trong vector hệ số $\mathbf{w}$.

Đồ thị của nó là một bề mặt parabolic.

Vì vậy, các đường đồng mức của hàm này là các đường ellipse có cùng tâm như trên <FigRef figs="12.7">Hình 12.7</FigRef>.

Tâm này chính là đáy của parabolic và là giá trị nhỏ nhất của hàm mất mát.

Các đường đồng mức được biểu diễn bởi các màu khác nhau với màu từ lam đậm đến lục, vàng, cam, đỏ, đỏ đậm thể hiện giá trị tăng dần.

<figure id="fig-12-7">
  <img src="/figures/ch12/fig-12-7.jpg" alt="Hình 12.7 Đường đi nghiệm với learning rate khác nhau">
  <figcaption><strong>Hình 12.7:</strong> Đường đi nghiệm của linear regression với các learning rate khác nhau.</figcaption>
</figure>

## 12.4 GD với momentum {#gd-momentum}

Trước hết, cùng nhắc lại thuật toán GD để tối ưu hàm mất mát $J(\theta)$:

1. Dự đoán một điểm khởi tạo $\theta = \theta_0$.
2. Cập nhật $\theta$ đến khi đạt được kết quả chấp nhận được:

$$\theta \gets \theta - \eta \nabla_\theta J(\theta) \tag{12.6}$$

với $\nabla_\theta J(\theta)$ là đạo hàm của hàm mất mát tại $\theta$.

**Gradient dưới góc nhìn vật lý**

Thuật toán GD thường được ví với tác dụng của trọng lực lên một hòn bi đặt trên một mặt có dạng một thung lũng như <FigRef figs="12.8">Hình 12.8a</FigRef>.

Bất kể ta đặt hòn bi ở A hay B thì cuối cùng hòn bi cũng sẽ lăn xuống và kết thúc ở vị trí C.

Tuy nhiên, nếu như bề mặt có hai đáy thung lũng như <FigRef figs="12.8">Hình 12.8b</FigRef> thì tùy vào việc đặt bi ở A hoặc B, vị trí cuối cùng tương ứng của bi sẽ ở C hoặc D (giả sử rằng ma sát đủ lớn và đà chưa quá lớn khiến bi không thể vượt dốc).

Điểm D chính là một điểm local minimum.

Nếu suy nghĩ một cách vật lý hơn, vẫn trong <FigRef figs="12.8">Hình 12.8b</FigRef>, nếu vận tốc ban đầu của bi khi ở điểm B đủ lớn, khi bi lăn đến điểm D, theo *đà*, bi có thể tiếp tục di chuyển lên dốc phía bên trái của D.

Và nếu giả sử vận tốc ban đầu lớn hơn nữa, bi có thể vượt dốc tới điểm E rồi lăn xuống C như trong <FigRef figs="12.8">Hình 12.8c</FigRef>.

Dựa trên quan sát này, một thuật toán được ra đời nhằm giúp GD thoát được các local minimum.

Thuật toán đó có tên là *momentum* (tức *theo đà*).

<figure id="fig-12-8">
  <img src="/figures/ch12/fig-12-8.jpg" alt="Hình 12.8 So sánh GD với hiện tượng vật lý">
  <figcaption><strong>Hình 12.8:</strong> So sánh GD với các hiện tượng vật lý.</figcaption>
</figure>

**GD với momentum**

Làm thế nào để biểu diễn *momentum* dưới dạng toán học?

Trong GD, chúng ta cần tính lượng thay đổi ở thời điểm $t$ để cập nhật vị trí mới cho nghiệm (tức *hòn bi*).

Nếu chúng ta coi đại lượng này như vận tốc $v_t$ trong vật lý, vị trí mới của *hòn bi* sẽ là $\theta_{t+1} = \theta_t - v_t$, với giả sử rằng mỗi vòng lặp là một đơn vị thời gian.

Dấu trừ thể hiện việc phải di chuyển ngược với đạo hàm.

Việc tiếp theo là tính đại lượng $v_t$ sao cho nó vừa mang thông tin của *độ dốc* (tức đạo hàm), vừa mang thông tin của *đà*, tức vận tốc trước đó $v_{t-1}$ (với giả sử rằng vận tốc ban đầu $v_0 = 0$).

Một cách đơn giản nhất, ta có thể lấy tổng có trọng số của chúng:

$$v_t = \gamma v_{t-1} + \eta \nabla_\theta J(\theta) \tag{12.7}$$

Trong đó $\gamma$ thường được chọn là một giá trị nhỏ hơn gần bằng một, thường là khoảng 0.9, $v_{t-1}$ là vận tốc tại thời điểm trước đó, $\nabla_\theta J(\theta)$ chính là độ dốc của điểm trước đó.

Sau đó, vị trí mới của *hòn bi* được xác định bởi

$$\theta \gets \theta - v_t = \theta - \eta \nabla_\theta J(\theta) - \gamma v_{t-1} \tag{12.8}$$

Sự khác nhau giữa GD thông thường và GD với momentum chỉ nằm ở thành phần cuối cùng của (12.8).

Thuật toán đơn giản này tỏ ra rất hiệu quả trong các bài toán thực tế.

Dưới đây là một ví dụ trong không gian một chiều.

Xét một hàm đơn giản có hai điểm local minimum, trong đó một điểm là global minimum

$$f(x) = x^2 + 10\sin(x) \tag{12.9}$$

với đạo hàm $f'(x) = 2x + 10\cos(x)$.

<FigRef figs="12.9">Hình 12.9</FigRef> thể hiện đường đi của nghiệm cho bài toán này khi không sử dụng momentum.

Ta thấy rằng thuật toán hội tụ nhanh chóng sau chỉ bốn vòng lặp.

Tuy nhiên, nghiệm dừng lại ở một điểm local minimum.

Trong khi đó, <FigRef figs="12.10">Hình 12.10</FigRef> thể hiện đường đi của nghiệm khi có sử dụng momentum.

Chúng ta thấy rằng *hòn bi* vượt được dốc thứ nhất nhờ có *đà*, theo quán tính tiếp tục vượt qua điểm global minimum, nhưng quay trở lại điểm này sau 50 vòng lặp rồi chuyển động chậm dần quanh đó tới khi dừng hẳn ở vòng lặp thứ 100.

Ví dụ này cho thấy momentum thực sự đã giúp nghiệm thoát được khu vực local minimum.

<figure id="fig-12-9">
  <img src="/figures/ch12/fig-12-9.jpg" alt="Hình 12.9 GD thông thường kẹt ở local minimum">
  <figcaption><strong>Hình 12.9:</strong> GD thông thường.</figcaption>
</figure>

<figure id="fig-12-10">
  <img src="/figures/ch12/fig-12-10.jpg" alt="Hình 12.10 GD với momentum vượt local minimum">
  <figcaption><strong>Hình 12.10:</strong> GD với momentum.</figcaption>
</figure>

Nếu biết trước điểm đặt bi ban đầu `theta`, đạo hàm của hàm mất mát tại một điểm bất kỳ `grad(theta)`, lượng thông tin lưu trữ từ vận tốc trước đó `gamma` và learning rate `eta`, chúng ta có thể viết hàm `GD_momentum` như sau.

```python
def GD_momentum(grad, theta_init, eta, gamma):
    # Suppose we want to store history of theta
    theta = [theta_init]
    v_old = np.zeros_like(theta_init)
    for it in range(100):
        v_new = gamma*v_old + eta*grad(theta[-1])
        theta_new = theta[-1] - v_new
        if np.linalg.norm(grad(theta_new))/np.array(theta_init).size < 1e-3:
            break
        theta.append(theta_new)
        v_old = v_new
    return theta
```

## 12.5 Nesterov accelerated gradient {#nesterov}

Momentum giúp *hòn bi* vượt qua được dốc local minimum.

Tuy nhiên, có một hạn chế chúng ta có thể thấy trong ví dụ trên: khi tới gần *đích*, *momentum* vẫn mất khá nhiều thời gian trước khi dừng lại, cũng chính vì có *đà*.

Một kỹ thuật có tên *Nesterov accelerated gradient* (NAG) [Nes07] giúp cho thuật toán momentum GD hội tụ nhanh hơn.

**Ý tưởng chính**

Ý tưởng trung tâm của thuật toán là *dự đoán vị trí của nghiệm trước một bước*.

Cụ thể, nếu sử dụng số hạng *momentum* $\gamma v_{t-1}$ để cập nhật thì ta có thể *xấp xỉ* được vị trí tiếp theo của nghiệm là $\theta - \gamma v_{t-1}$.

Vậy, thay vì sử dụng gradient của điểm hiện tại, NAG *đi trước một bước*, sử dụng gradient của điểm *được dự đoán là vị trí tiếp theo*.

Ý tưởng này được thể hiện trên <FigRef figs="12.11">Hình 12.11</FigRef>.

- Với momentum thông thường, *lượng thay đổi là tổng của hai vector*: momentum vector và gradient ở thời điểm hiện tại.
- Với Nesterov momentum, *lượng thay đổi là tổng của hai vector*: momentum vector và gradient của điểm được dự đoán là vị trí tiếp theo.

<figure id="fig-12-11">
  <img src="/figures/ch12/fig-12-11.jpg" alt="Hình 12.11 Ý tưởng Nesterov accelerated gradient">
  <figcaption><strong>Hình 12.11:</strong> Ý tưởng của Nesterov accelerated gradient.</figcaption>
</figure>

Sự khác nhau giữa momentum và NAG nằm ở điểm lấy đạo hàm.

Ở momentum, *điểm được lấy đạo hàm chính là vị trí hiện tại của nghiệm*.

Ở NAG, *điểm được lấy đạo hàm là điểm có được nếu sử dụng momentum*.

**Công thức cập nhật**

Công thức cập nhật của NAG được cho như sau:

$$v_t = \gamma v_{t-1} + \eta \nabla_\theta J(\theta - \gamma v_{t-1}) \tag{12.10}$$

$$\theta \gets \theta - v_t \tag{12.11}$$

Đoạn code dưới đây là hàm cho NAG.

```python
def GD_NAG(grad, theta_init, eta, gamma):
    theta = [theta_init]
    v = [np.zeros_like(theta_init)]
    for it in range(100):
        v_new = gamma*v[-1] + eta*grad(theta[-1] - gamma*v[-1])
        theta_new = theta[-1] - v_new
        if np.linalg.norm(grad(theta_new))/np.array(theta_init).size < 1e-3:
            break
        theta.append(theta_new)
        v.append(v_new)
    return theta
```

**Ví dụ minh họa**

Chúng ta cùng áp dụng cả GD với momentum và GD với NAG cho bài toán linear regression đề cập ở trên.

<FigRef figs="12.12">Hình 12.12</FigRef> thể hiện đường đi của nghiệm khi sử dụng hai phương pháp này.

<FigRef figs="12.12">Hình 12.12a</FigRef> là đường đi của nghiệm với phương pháp momentum.

Nghiệm đi khá *zigzag* và mất nhiều vòng lặp hơn.

<FigRef figs="12.12">Hình 12.12b</FigRef> là đường đi của nghiệm với phương pháp NAG, nghiệm hội tụ nhanh hơn, và đường đi ít *zigzag* hơn.

<figure id="fig-12-12">
  <img src="/figures/ch12/fig-12-12.jpg" alt="Hình 12.12 So sánh momentum và NAG">
  <figcaption><strong>Hình 12.12:</strong> Đường đi của nghiệm cho bài toán linear regression với hai phương pháp gradient descent khác nhau. NAG cho nghiệm mượt hơn và nhanh hơn.</figcaption>
</figure>

## 12.6 Stochastic gradient descent {#stochastic-gd}

### 12.6.1 Batch gradient descent

Thuật toán GD được đề cập từ đầu chương tới hiện tại còn được gọi là *batch GD*.

Batch ở đây được hiểu là *tất cả*, tức khi cập nhật các tham số $\theta$, chúng ta sử dụng **tất cả** các điểm dữ liệu $\mathbf{x}_i$.

Hạn chế của việc này là khi lượng cơ sở dữ liệu lớn, có thể tới hàng triệu, việc tính toán đạo hàm trên toàn bộ dữ liệu tại mỗi vòng lặp sẽ tốn rất nhiều thời gian.

*Online learning là khi cơ sở dữ liệu được cập nhật liên tục, mỗi lần tăng thêm vài điểm dữ liệu mới, yêu cầu cập nhật mô hình mới. Kéo theo đó là mô hình cũng phải được thay đổi một chút để phù hợp với dữ liệu mới. Nếu làm theo batch GD, tức tính lại đạo hàm của hàm mất mát tại tất cả các điểm dữ liệu, độ phức tạp tính toán sẽ rất cao. Lúc đó, thuật toán có thể không còn mang tính online nữa do mất quá nhiều thời gian tính toán.*

Một thuật toán đơn giản hơn, chấp nhận việc có sai số một chút nhưng lại có lợi ích tính toán cao, thường được sử dụng có tên gọi là *stochastic gradient descent* (SGD).

### 12.6.2 Stochastic gradient descent

Trong SGD, tại một thời điểm (vòng lặp–iteration), ta chỉ tính đạo hàm của hàm mất mát dựa trên *chỉ một* điểm dữ liệu $\mathbf{x}_i$ rồi cập nhật $\theta$ dựa trên đạo hàm này.

Chú ý rằng hàm mất mát thường được lấy trung bình trên mỗi điểm dữ liệu nên đạo hàm tại một điểm cũng *được kỳ vọng là khá gần* với đạo hàm của hàm mất mát trên mọi điểm dữ liệu.

Sau khi duyệt qua tất cả các điểm dữ liệu, thuật toán lặp lại quá trình trên.

Biến thể đơn giản này trên thực tế làm việc rất hiệu quả.

**epoch**

Mỗi lần duyệt một lượt qua *tất cả* các điểm trên toàn bộ dữ liệu được gọi là một *epoch* (số nhiều *epochs*).

Với GD thông thường, mỗi epoch ứng với một lần cập nhật $\theta$.

Với SGD, mỗi epoch ứng với $N$ lần cập nhật $\theta$ với $N$ là số điểm dữ liệu.

Nhìn vào một mặt, việc cập nhật từng điểm một như thế này có thể làm giảm đi tốc độ thực hiện một epoch.

Nhưng nhìn vào một mặt khác, với SGD, nghiệm có thể hội tụ sau vài epoch.

Vì vậy, SGD phù hợp với các bài toán có lượng cơ sở dữ liệu lớn và các bài toán yêu cầu mô hình thay đổi liên tục như online learning.

Với một mô hình đã được huấn luyện từ trước, khi có thêm dữ liệu, ta có thể chỉ cần chạy thêm một vài epoch nữa là đã có nghiệm hội tụ.

**Thứ tự lựa chọn điểm dữ liệu**

Một điểm cần lưu ý đó là sau mỗi epoch, chúng ta cần *xáo trộn* (*shuffle*) thứ tự của các dữ liệu để đảm bảo tính ngẫu nhiên.

Việc này cũng ảnh hưởng tới hiệu năng của SGD.

Đây cũng chính là lý do thuật toán này có chứa từ *stochastic* (*ngẫu nhiên*).

Một cách toán học, quy tắc cập nhật của SGD là

$$\theta \gets \theta - \eta \nabla_\theta J(\theta; \mathbf{x}_i, \mathbf{y}_i) \tag{12.12}$$

trong đó $J(\theta; \mathbf{x}_i, \mathbf{y}_i) \triangleq J_i(\theta)$ là hàm mất mát với chỉ một điểm dữ liệu thứ $i$.

Các thuật toán biến thể của GD như momentum hay NAG hoàn toàn có thể được áp dụng vào SGD.

### 12.6.3 Mini-batch gradient descent

Khác với SGD, mini-batch sử dụng một số lượng $k$ lớn hơn một (nhưng vẫn nhỏ hơn tổng số điểm dữ liệu $N$ rất nhiều) để cập nhật ở mỗi *iteration*.

Giống với SGD, mini-batch GD bắt đầu mỗi epoch bằng việc xáo trộn ngẫu nhiên dữ liệu rồi chia toàn bộ dữ liệu thành các *mini-batch*, mỗi *mini-batch* có $k$ điểm dữ liệu (trừ mini-batch cuối có thể có ít hơn nếu $N$ không chia hết cho $k$).

Ở mỗi vòng lặp, thuật toán này lấy ra một mini-batch để tính toán đạo hàm rồi cập nhật.

Một epoch cũng là khi thuật toán chạy hết dữ liệu một lượt.

Như vậy, *một epoch bao gồm xấp xỉ $N/k$ lần iteration*.

Mini-batch GD được sử dụng trong hầu hết các thuật toán machine learning, đặc biệt là trong deep learning.

Giá trị $k$ được gọi là *batch size* (không phải *mini-batch size*) thường được chọn là khoảng từ vài chục đến vài trăm.

<FigRef figs="12.13">Hình 12.13</FigRef> là ví dụ về giá trị của hàm mất mát của một bài toán khác phức tạp hơn mỗi khi cập nhật tham số $\theta$ khi sử dụng mini-batch gradient descent.

Mặc dù giá trị của hàm mất mát sau các vòng lặp không phải lúc nào cũng giảm, chúng ta vẫn thấy rằng giá trị này có xu hướng giảm và hội tụ.

<figure id="fig-12-13">
  <img src="/figures/ch12/fig-12-13.jpg" alt="Hình 12.13 Hàm mất mát khi dùng mini-batch GD">
  <figcaption><strong>Hình 12.13:</strong> Ví dụ về giá trị hàm mất mát sau mỗi iteration khi sử dụng mini-batch gradient descent. Hàm mất mát <em>nhảy lên nhảy xuống</em> (<em>fluctuate</em>) sau mỗi lần cập nhật nhưng nhìn chung giảm dần và có xu hướng hội tụ.</figcaption>
</figure>

## 12.7 Thảo luận {#thao-luan}

### 12.7.1 Điều kiện dừng thuật toán

Có một điểm chúng ta chưa đề cập kỹ–khi nào thì nên dừng thuật toán gradient descent?

Trong thực nghiệm, chúng ta có thể kết hợp các phương pháp sau.

1. Giới hạn số vòng lặp. Một nhược điểm của cách làm này là có thể thuật toán dừng lại trước khi nghiệm đủ tốt. Tuy nhiên, đây là phương pháp phổ biến nhất và cũng dễ đảm bảo rằng chương trình chạy không quá lâu.
2. So sánh gradient của nghiệm tại hai lần cập nhật liên tiếp, khi nào giá trị này đủ nhỏ thì dừng lại. Phương pháp này cũng có một nhược điểm lớn là việc tính đạo hàm đôi khi trở nên quá phức tạp.
3. So sánh giá trị của hàm mất mát của nghiệm tại hai lần cập nhật liên tiếp, khi nào giá trị này đủ nhỏ thì dừng lại. Nhược điểm của phương pháp này là nếu tại một thời điểm, đồ thị hàm số có dạng *bằng phẳng* tại một khu vực nhưng khu vực đó không chứa điểm local minimum, thuật toán cũng dừng lại trước khi đạt giá trị mong muốn.
4. Vừa chạy gradient descent, vừa kiểm tra kết quả. Một kỹ thuật thường được sử dụng nữa là cho thuật toán chạy với số lượng vòng lặp cực lớn. Trong quá trình chạy, chương trình thường xuyên kiểm tra chất lượng mô hình bằng cách áp dụng nó lên dữ liệu tập huấn luyện và/hoặc validation. Đồng thời, mô hình sau một vài vòng lặp được lưu lại trong bộ nhớ. Mô hình tốt nhất có thể không phải là mô hình với số vòng lặp lớn hơn.

### 12.7.2 Đọc thêm

Source code trong chương này có thể được tìm thấy tại <https://goo.gl/RJrRv7>.

Ngoài các thuật toán đã đề cập trong chương này, rất nhiều thuật toán khác giúp cải thiện gradient descent được đề xuất gần đây [Rud16].

Bạn đọc có thể đọc thêm AdaGrad [DHS11], RMSProp [TH12], Adam [KB14], v.v..

Các trang web và video dưới đây cũng là các tài liệu tốt cho gradient descent.

1. *An overview of gradient descent optimization algorithms* (<https://goo.gl/AGwbbg>).
2. *Stochastic Gradient descent–Wikipedia* (<https://goo.gl/pmuLzk>).
3. *Stochastic gradient descent–Andrew Ng* (<https://goo.gl/jqBf2N>).
4. *An Interactive Tutorial on Numerical Optimization* (<https://goo.gl/t85mvA>).
5. *Machine Learning cơ bản, Bài 7, 8* (<https://goo.gl/US17PP>).

[^1]: Đây chính là lý do phương pháp này được gọi là gradient descent–*descent* nghĩa là *đi ngược*
[^2]: Giả sử rằng các thư viện đã được khai báo đầy đủ
