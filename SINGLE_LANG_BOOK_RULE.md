# RULE TỔNG QUÁT — Xây dựng web đọc sách 1 ngôn ngữ (VitePress · PWA)

> Tài liệu quy chuẩn dùng chung cho mọi đầu sách tự học **một ngôn ngữ** trong gia đình (Tiếng Việt hoặc Tiếng Anh: Y khoa, Toán học, Vật lý, Tin học, Kỹ thuật, Kinh tế, Khoa học, Sách tổng quát…). Khi bắt đầu một cuốn sách mới, chỉ cần đưa tệp PDF gốc kèm file rule này để tái lập toàn bộ kiến trúc và quy trình chuẩn.

---

## 1. Kiến trúc hệ thống (1 ngôn ngữ · 1 cột trải rộng · Offline & PWA)

- **Nền tảng**: VitePress (tĩnh, chạy 100% offline qua `npm run dev` hoặc `npm run preview`, sẵn sàng deploy Vercel, tìm kiếm cục bộ `search: { provider: 'local' }`).
- **Giao diện 1 cột trải rộng thoáng mắt**: Không cần chia 2 cột hay chuyển ngôn ngữ — tập trung vào trải nghiệm đọc rõ ràng, dễ chịu cho chữ, bảng biểu, hình vẽ và công thức (`--vp-layout-max-width: 1440px`, `.content-container` rộng `880px–1040px`).
- **Ghim cố định thanh điều hướng trên cả Web lẫn App/Mobile (`< 960px`)**:
  - Ghi đè CSS mặc định của VitePress để `.VPNav` luôn là `position: fixed; top: 0` trên mọi kích thước màn hình (kèm `padding-top: env(safe-area-inset-top, 0px)` cho tai thỏ khi cài PWA/App trên điện thoại/iPad).
  - Đẩy `.VPContent`, `.VPLocalNav`, `.VPNavScreen`, `.VPSidebar` xuống đúng `calc(var(--vp-nav-height) + env(safe-area-inset-top, 0px))` để `.VPLocalNav` dính (`sticky`) ngay dưới `.VPNav`, không bị trôi mất thanh điều hướng hay đè lên nội dung khi cài App.
  - Tăng `scroll-margin-top` cho `figure[id]` và tiêu đề `h1/h2/h3[id]` để bấm nhảy neo không bị thanh điều hướng che khuất.
- **Nút cài đặt App 1 chạm (`⬇ Cài app` · PWA + `PwaInstall.vue`)**:
  - Đầy đủ `public/manifest.webmanifest` (`display: "standalone"`), bộ icon PNG/SVG (`icon-192.png`, `icon-512.png`, `maskable-512.png`, `apple-touch-icon.png`, `icon-32.png`, `icon.svg`), trang ngoại tuyến `public/offline.html`, Service Worker (`public/sw.js` precache + cache-first cho ảnh/JS/CSS/font, network-first cho trang, bỏ qua request dev/HMR của Vite) và thẻ `<head>` PWA trong `.vitepress/config.mts`.
  - Bắt sớm sự kiện `beforeinstallprompt` ngay trong `enhanceApp` (`pwaInstall.ts`) và đăng ký `/sw.js` ở mọi môi trường để không bao giờ lỡ lời mời cài đặt.
  - Component `PwaInstall.vue` hiển thị nút nổi gọn **`⬇ Cài app`** ở góc dưới trái (kèm nút `×` ẩn 7 ngày, tự ẩn khi đã cài `standalone`):
    - **Android / Chrome / Edge:** Bấm là mở ngay hộp thoại cài đặt App native 1 chạm (`deferredPrompt.prompt()`).
    - **iOS Safari:** Mở bottom sheet hướng dẫn 3 bước rõ ràng (*Chia sẻ → Thêm vào MH chính → Thêm*).
    - **Tự báo cập nhật:** Hiện thanh nổi `"Đã có bản sách mới · Tải lại"` khi Service Worker có phiên bản mới.
- **Bố cục "mạch nào ra mạch đấy"**:
  - **Thanh ngang chọn chương (`ChapterNav.vue`)**: Dải pill liệt kê các chương lớn trên Navbar, cuộn ngang mượt kèm 2 nút mũi tên tròn `‹` / `›` tự động bật/mờ khi danh sách dài hơn màn hình; màn hình nhỏ (`< 960px`) tự chuyển dải trượt xuống ngay đầu bài đọc (`doc-before`) để không ăn bớt chiều cao đọc trên điện thoại.
  - **Sidebar trái**: Khai báo `sidebar` theo từng đường dẫn chương (`'/ch01/': [...]`, `'/ch02/': [...]`) để **chỉ hiển thị các tiểu mục của chương đang học**, kèm nút mũi tên ẩn/hiện `SidebarToggle.vue` trên Desktop (nhớ trạng thái qua `localStorage`).
  - **Mục lục phải (`outline: [2, 3]`)** + nút **Mục trước / Mục tiếp theo** giữ nguyên của `layout: doc`.
- **Tổ chức thư mục chuẩn**:
  - `index.md` — Trang chủ + bảng lộ trình toàn bộ các chương.
  - `chXX/<slug-tieu-muc>.md` — **1 file duy nhất** cho mỗi tiểu mục (chứa trực tiếp văn bản Markdown, `<CalloutBox>`, `<figure>`, bảng Markdown, công thức LaTeX).
  - `public/figs/chXX/fig-X-Y.jpg` — Hình vẽ/sơ đồ tách gọn theo từng chương.
  - `public/manifest.webmanifest`, `public/sw.js`, `public/offline.html`, `public/icons/*` — Bộ tài nguyên PWA & cài đặt App.
  - `.vitepress/data/figs.json` — Danh mục metadata hình tự động sinh từ các file `.md` (phục vụ Lightbox `<FigRef>`).
  - `PROGRESS.md` & `_tools/state.json` — Theo dõi tiến độ bóc tách theo từng tệp nhỏ (checkpoint), loại trừ khỏi build qua `srcExclude`.

---

## 2. Bộ Component tiêu chuẩn (`.vitepress/theme/`)

| Component / Module | Vai trò & Quy chuẩn |
|---|---|
| `ChapterNav.vue` | Dải chọn chương ngang có mũi tên `‹` `›`, tự cuộn chương hiện tại vào tầm nhìn, đánh dấu chương chưa hoàn thiện bằng nét đứt mờ. |
| `SidebarToggle.vue` | Nút mũi tên `‹` / `›` ẩn/hiện sidebar trái trên Desktop để đọc rộng hơn, nhớ trạng thái qua `localStorage`. |
| `pwaInstall.ts` + `PwaInstall.vue` | Bắt sớm `beforeinstallprompt`, hiển thị nút nổi **`⬇ Cài app`** ở góc dưới trái kèm nút ẩn 7 ngày; bấm cài trực tiếp 1 chạm trên Android/Chrome/Edge, mở hướng dẫn 3 bước trên iOS Safari, và thông báo tải lại khi có bản mới. |
| `FigRef.vue` | Nút bấm inline trên tham chiếu hình (`<FigRef figs="2.14">Hình 2.14</FigRef>`), mở **Lightbox Modal** (`Teleport to="body"`) phóng to hình vẽ ngay giữa màn hình kèm chú thích và link nhảy tới vị trí hình gốc trong bài. |
| `CalloutBox.vue` *(hoặc `ClinicalBox.vue`)* | Hộp nổi bật cho các khối đặc thù: **Định nghĩa**, **Định lý / Bổ đề / Hệ quả**, **Chứng minh**, **Ví dụ / Bài tập**, **Ghi chú / Mở rộng**, hoặc **Liên hệ lâm sàng / Ca bệnh** (phân màu rõ theo thuộc tính `badge`). |

---

## 3. Quy trình chuyển đổi từ PDF sang Web 1 ngôn ngữ

### Bước 1: Quét cấu trúc chương & mục lục
- Đọc PDF outline (`doc.getOutline()`) và quét tiêu đề theo cỡ chữ để chốt bản đồ chương → tiểu mục (mỗi trang tiểu mục dài khoảng 5–15 trang sách gốc để đọc vừa tầm và tải nhanh).
- Tạo `_tools/state.json` và `PROGRESS.md` để chia nhỏ công việc, có thể dừng và tiếp tục ở bất kỳ tiểu mục nào.

### Bước 2: Trích xuất chữ không mất dữ liệu (Lossless)
- Trích toàn bộ văn bản kèm tọa độ `(x, y, h)` theo đúng thứ tự cột (1 cột hoặc 2 cột trái/phải) bằng `pdfjs-dist`, **không** lọc bỏ hộp phụ, chú thích chân trang, ghi chú bên lề hay bảng biểu.

### Bước 3: Trích xuất hình vẽ giữ nguyên nhãn gốc (Quan trọng)
- **Không** chỉ tách ảnh raster thô từ PDF (vì sách giáo khoa thường đặt nhãn chữ, đường chỉ dẫn, mũi tên và nhiều sơ đồ ở lớp vector).
- **Cách chuẩn**: Render các trang chứa hình bằng `pdfjs-dist` + `@napi-rs/canvas` ở độ phân giải `scale = 2.0`, tạo ảnh lưới tọa độ (contact sheets) để kiểm tra và cắt chính xác từng hình vào `public/figs/chXX/fig-X-Y.jpg`, sau đó rà soát bằng ảnh tổng hợp (verify sheet) đảm bảo **0 hình bị cắt mất nhãn chữ** và **0 hình dính chữ văn bản ngoài lề**.

### Bước 4: Biên tập sạch & trình bày Markdown chuẩn
- Nguyên tắc biên tập:
  - Giữ **nguyên vẹn nội dung và mạch lập luận** của sách gốc (nối sạch từ bị gạch nối xuống dòng, sửa lỗi nhận diện ký tự/ligature `fi/fl/tt` nếu có từ PDF, không bỏ sót ý).
  - **Bảng biểu (Tables):** Dùng bảng Markdown thuần đặt trọn chiều rộng khung đọc; chỉ giữ dạng ảnh với bảng quá phức tạp có hình vẽ lồng bên trong.
  - **Hình vẽ:** Đặt `<figure id="fig-X-Y">` (thêm `data-figs="X.Y X.YA X.YB"` nếu 1 ảnh chứa nhiều hình con) kèm `<figcaption><strong>Hình X.Y</strong> ...</figcaption>`.
  - **Tham chiếu hình:** Bọc mọi cụm tham chiếu hình trong bài bằng `<FigRef figs="X.Y">Hình X.Y</FigRef>` để bấm xem phóng to tại chỗ mà không phải cuộn ngược lên/xuống.
  - **Hộp đặc biệt:** Bọc các khung *Ví dụ*, *Định lý*, *Lưu ý*, *Ca lâm sàng* trong `<CalloutBox title="..." badge="...">`.
  - **Frontmatter YAML:** Luôn đặt chuỗi trong dấu ngoặc kép `"` nếu có dấu hai chấm `:` (vd: `description: "Chương 1: ..."`).

### Bước 5: Đồng bộ & kiểm tra tự động
- Chạy `npm run check` (gồm 3 bước tự động):
  1. `node _tools/sync-figs.mjs` — quét toàn bộ `ch*/*.md`, cập nhật `.vitepress/data/figs.json`.
  2. `vitepress build` — biên dịch tĩnh toàn trang, phát hiện lỗi Markdown/YAML/Vue.
  3. `node _tools/check-site.mjs` — kiểm tra 100% ảnh trong Markdown và `figs.json` tồn tại trên đĩa, 100% mã `<FigRef>` khớp `figs.json`, và xác nhận đủ tài nguyên PWA trong `.vitepress/dist/`.
- Chú ý loại trừ các file tài liệu/công cụ nội bộ (`PROGRESS.md`, `SINGLE_LANG_BOOK_RULE.md`, `CONCEPT.md`, `_tools/**`) trong `srcExclude` của `.vitepress/config.mts`.

---

## 4. Quy chuẩn bổ sung cho Sách Toán & Khoa học có công thức (LaTeX)

**Tuyệt đối ưu tiên render công thức bằng LaTeX thay vì cắt ảnh**, vì công thức LaTeX sắc nét ở mọi độ phóng đại, tự đổi màu theo Dark/Light mode, copy/tìm kiếm được và dung lượng siêu nhẹ.

### 4.1. Cấu hình VitePress hỗ trợ LaTeX offline
1. Cài gói render toán học ở gốc repo:
   ```powershell
   npm install -D markdown-it-mathjax3
   ```
   *(Hoặc dùng `markdown-it-katex` + CSS KaTeX cài cục bộ nếu muốn render siêu nhanh và hỗ trợ font KaTeX offline).*
2. Bật trong `.vitepress/config.mts`:
   ```ts
   export default defineConfig({
     markdown: {
       math: true
     },
     // ...
   })
   ```
3. Cú pháp viết trong bài:
   - Công thức cùng dòng (inline): `$f(x) = \int_a^b g(t)\,dt$`
   - Công thức tách dòng (display): đặt `$$ ... $$` trên dòng riêng.
   - Ký tự `$` thường (tiền tệ) thoát bằng `\$`.

### 4.2. Quy trình trích xuất công thức từ PDF / OCR sang LaTeX
- **Tại sao không dùng raw `pdfjs-dist` text cho công thức?** Vì PDF tách tử số, mẫu số, chỉ số trên/dưới, dấu tích phân thành các ký tự rời theo tọa độ nên trích text thuần sẽ bị vỡ công thức.
- **Quy trình chuẩn cho sách Toán / Vật lý / Kỹ thuật**:
  1. Render từng trang PDF ra ảnh PNG sắc nét (`scale = 2.0`, giống Bước 3 ở trên).
  2. Chuyển trang ảnh sang Markdown + LaTeX bằng một trong hai hướng:
     - **OCR chuyên toán mã nguồn mở (chạy máy cá nhân):** **Marker** (`marker-pdf`), **MinerU**, **Nougat** (Meta), hoặc **Pix2Tex / RapidLaTeXOCR** (nhận diện chính xác công thức phức tạp, ma trận, hệ phương trình thành LaTeX chuẩn).
     - **AI Vision trực tiếp đọc trang ảnh:** dùng model AI đọc ảnh trang sách và xuất trực tiếp văn bản sạch + LaTeX chuẩn.
  3. **Chỉ giữ dạng ảnh** cho hình vẽ hình học, đồ thị hàm số, mạch điện, sơ đồ minh họa; còn **toàn bộ phương trình, định lý, chứng minh, bảng biến thiên dạng ký hiệu** đều để LaTeX thuần.
  4. **Kiểm tra tự động cho sách Toán:** mở rộng `check-site.mjs` để kiểm tra cân bằng dấu `$` / `$$`, kiểm tra cú pháp `\frac`, `\begin{...}`/`\end{...}` khớp nhau, và xác nhận `vitepress build` biên dịch toán học không lỗi.

### 4.3. Quy ước trình bày sách Toán / Khoa học
- Dùng component `CalloutBox.vue` với `badge` phân màu rõ ràng cho từng loại khối:
  - `Định nghĩa` *(hoặc `Definition`)*
  - `Định lý` / `Bổ đề` / `Hệ quả` *(hoặc `Theorem` / `Lemma` / `Corollary`)*
  - `Chứng minh` *(hoặc `Proof`)*
  - `Ví dụ` / `Bài tập` *(hoặc `Example` / `Exercise`)*
  - `Ghi chú` / `Nhận xét` *(hoặc `Remark` / `Note`)*
