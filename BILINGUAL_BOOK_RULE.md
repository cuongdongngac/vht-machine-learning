# RULE TỔNG QUÁT — Xây dựng web học sách song ngữ Anh–Việt (VitePress)

> Tài liệu quy chuẩn dùng chung cho mọi đầu sách tự học song ngữ trong gia đình (Y khoa, Toán học, Vật lý, Tin học, Khoa học…). Khi bắt đầu một cuốn sách mới, chỉ cần đưa tệp PDF gốc kèm file rule này để tái lập toàn bộ kiến trúc và quy trình chuẩn.

---

## 1. Kiến trúc hệ thống (1 chế độ Song ngữ duy nhất)

- **Nền tảng**: VitePress (tĩnh, chạy 100% offline qua `npm run dev` hoặc `npm run preview`, tìm kiếm cục bộ `search: { provider: 'local' }`).
- **Chỉ 1 giao diện Song ngữ đối chiếu 2 cột** (nguyên văn tiếng Anh bên trái, bản dịch chuyên ngành tiếng Việt bên phải, ngang hàng từng đoạn) — **không** tạo thêm tab/locale đơn ngữ thừa.
- **Bố cục "mạch nào ra mạch đấy" & ghim cố định toàn bộ thanh điều hướng trên cả Web lẫn App/Mobile (`< 960px`)**:
  - **Thanh ngang chọn chương (`ChapterNav.vue`)**: Dải pill liệt kê các chương lớn trên Navbar (`#nav-bar-content-before`), cuộn ngang mượt kèm 2 nút mũi tên tròn `‹` / `›` tự động bật/mờ khi danh sách dài hơn màn hình (tránh tràn dòng kể cả khi có 10–20 chương). Trên màn hình nhỏ / App (`< 960px`), render ở slot `#layout-top` và **ghim cố định (`position: fixed`) ngay dưới `.VPNav`** (không đặt trong `#doc-before`), tự căn giữa pill bằng `scroller.scrollTo({ left })` thay vì `scrollIntoView` để không trôi và không giật cuộn dọc.
  - **Ghim cố định tuyệt đối khi chạy App/PWA (`< 960px`)**:
    - Dùng `position: fixed !important` + khóa lớp GPU (`transform: translate3d(0, 0, 0); backface-visibility: hidden;`) cho cả 3 tầng: `.VPNav` (`top: 0`, kèm `padding-top: env(safe-area-inset-top, 0px)` cho tai thỏ/Dynamic Island, `z-index: 50`), `.chapter-nav--mobile` (`top: var(--book-nav-offset)`, `z-index: 46`) và `.VPLocalNav` (`top: calc(var(--book-nav-offset) + var(--book-chapter-nav-height))`, `z-index: 44`, không dùng `position: sticky`, ẩn `.VPLocalNav.empty:not(.has-sidebar)` ở trang không có sidebar).
    - Đặt `html, body { overflow-x: clip; overscroll-behavior-y: none; }` để chặn rubber-band kéo tụt thanh điều hướng khi chạy PWA `standalone`; đẩy `.VPContent` / `.VPContent.has-sidebar` và `scroll-margin-top` xuống đúng tổng chiều cao các thanh cố định.
    - Chống tràn ngang viewport (`scrollWidth <= innerWidth`) trên `< 960px`: `.vp-doc table` phải để `display: block; max-width: 100%; overflow-x: auto;` trên Mobile/App (chỉ để `display: table` trên `>= 960px`) và `.katex-display` có `max-width: 100%; overflow-x: auto;`. Tăng `CACHE_NAME` trong `sw.js` mỗi khi cập nhật CSS/layout điều hướng.
  - **Sidebar trái**: Khai báo `sidebar` theo từng đường dẫn chương (`'/ch01/': [...]`, `'/ch02/': [...]`) để **chỉ hiển thị các tiểu mục của chương đang học**, luôn ngắn gọn, dễ tập trung.
  - **Mục lục phải (`outline: [2, 3]`)** + nút **Mục trước / Mục tiếp theo** giữ nguyên của `layout: doc`, mở rộng chiều rộng cột nội dung (`--vp-layout-max-width: 1560px`, `.content-container` rộng `1020px–1180px`) đủ thoáng cho 2 cột song ngữ.
- **Tổ chức thư mục chuẩn**:
  - `site/index.md` — Trang chủ + bảng lộ trình toàn bộ các chương.
  - `site/chXX/<slug-tieu-muc>.md` — **1 file duy nhất** cho mỗi tiểu mục (chứa trực tiếp các khối `<Parallel>`, `<ClinicalBox>`, `<figure>`, bảng Markdown).
  - `site/public/figs/chXX/fig-X-Y.jpg` — Hình vẽ **bản gốc tiếng Anh** tách gọn theo từng chương.
  - `site/public/figs-vi/chXX/fig-X-Y.jpg` — Thư mục riêng chứa **bản tiếng Việt** đối xứng đúng tên file (mặc định tự nhân bản từ ảnh EN khi chưa Việt hóa; khi chỉnh tay hoặc Việt hóa hàng loạt chỉ cần ghi đè đúng tên file trong thư mục này).
  - `site/.vitepress/data/figs.json` — Danh mục metadata hình tự động sinh từ các file `.md` (gồm cả đường dẫn EN/VI và trạng thái Việt hóa).
  - `site/.vitepress/data/fig-catalog.json` & `FIG_CATALOG.csv` — **Danh mục theo dõi ảnh toàn sách** (mở được bằng Excel), tự động so sánh mã băm SHA-256 giữa `figs/` và `figs-vi/` để phân loại trạng thái `pending` (chờ Việt hóa) / `localized` (đã Việt hóa hoặc thay thủ công) / `no-label` (không cần dịch nhãn).

---

## 2. Bộ Component tiêu chuẩn (`site/.vitepress/theme/components/`)

| Component | Vai trò & Quy chuẩn |
|---|---|
| `ChapterNav.vue` | Dải chọn chương ngang có mũi tên `‹` `›`, tự cuộn ngang (`scrollTo`) chương hiện tại vào tầm nhìn, ghim cố định (`position: fixed` qua `#layout-top`) ngay dưới Navbar trên Mobile/App (`< 960px`), đánh dấu chương chưa dịch bằng nét đứt mờ. |
| `Parallel.vue` | Khối 2 cột Anh (`#en`) – Việt (`#vi`) ngang hàng; mobile (`≤ 820px`) tự xếp chồng với viền màu phân biệt EN / VI. |
| `FigRef.vue` | Nút bấm inline trên tham chiếu hình (`<FigRef figs="2.14">Fig. 2.14</FigRef>`), tự nhận biết đang bấm từ cột **EN** (mở ảnh gốc `figs/`) hay cột **VI** (mở bản `figs-vi/`), mở **Lightbox Modal** (`Teleport to="body"`) căn giữa màn hình kèm nút lật nhanh `EN \| VI`, nhãn trạng thái và link nhảy tới hình gốc. |
| `FigLangControl.vue` | Nút gạt mặc định `Ảnh: EN \| VI` trên thanh điều hướng + thanh chuyển đổi `EN \| VI` tự động gắn lên từng `<figure>` trong bài đọc (không cần sửa Markdown). |
| `ClinicalBox.vue` *(hoặc `CalloutBox.vue`)* | Hộp nổi bật cho phần ứng dụng lâm sàng (*In the clinic*, *Clinical cases*) — với sách Toán/Khoa học có thể dùng cùng kiểu hộp cho **Định lý (Theorem)**, **Chứng minh (Proof)**, **Ví dụ (Example)**, **Ghi chú (Remark)**. |
| `InstallApp.vue` | Nút nổi **Cài đặt App** (PWA): bắt sự kiện `beforeinstallprompt` trên Android/Desktop, hiện hướng dẫn *Add to Home Screen* trên iOS, ẩn khi đã cài (`standalone`) hoặc người dùng tắt. |

### 2.1. Quy chuẩn tiêu đề dùng chung (Shared Titles)

Mọi tiêu đề song ngữ dùng chung đều tuân thủ: **dòng EN in đậm phía trên, dòng VI nằm dưới — chữ nghiêng, cỡ nhỏ hơn, căn giữa**:

- Tiêu đề chương: `<h1>` EN căn giữa + `<p class="chapter-subtitle-vi">` ngay dưới.
- Tiêu đề phần (trang chủ): `<h3 class="part-title">` EN căn giữa + `<p class="section-subtitle-vi">` ngay dưới.
- `SharedBlock` / `CalloutBox`: header xếp chồng căn giữa — badge (tự tách `EN · VI` thành 2 dòng), rồi `title` EN, rồi `titleVi` nghiêng nhỏ.
- Không viết EN và VI trên cùng một dòng tiêu đề (trừ nhãn điều hướng sidebar/pill cần gọn).

### 2.2. Quy chuẩn trình bày đoạn văn

- Đoạn văn thân bài (`.parallel-body p`, `.shared-block-body p`, `.callout-content p`) luôn **căn đều 2 bên (justify)** kèm `hyphens: auto` cho cảm giác sách in.
- Cột `#en` và `#vi` phải có **cấu trúc trình bày tương đương**: chỗ nào VI tách gạch đầu dòng / đánh số / in đậm điểm chốt thì EN cũng tách và in đậm tương ứng — chỉ thêm ký tự Markdown (`**`, `-`, `1.`), **tuyệt đối không đổi câu chữ gốc tiếng Anh**. Kiểm tra bằng `node _tools/verify-en-format.mjs site/chXX/<file>.md` (so sánh dãy từ trước/sau khi format).

### 2.3. PWA (cài đặt app + đọc offline)

- `site/public/manifest.webmanifest` + `site/public/icons/*.png` (tạo bằng `node _tools/gen-pwa-icons.mjs`, gồm bản `maskable` và `apple-touch-icon`).
- `site/public/sw.js` — service worker *stale-while-revalidate* cho mọi request GET cùng origin (đăng ký trong `theme/index.ts`, chỉ bản `PROD`).
- Khai báo PWA trong `head` của `site/.vitepress/config.mts` (`manifest`, `theme-color`, `apple-touch-icon`, `mobile-web-app-capable`).
- `site/vercel.json` giữ header `Cache-Control: no-cache` cho `/sw.js` để bản mới lan tỏa ngay.

---

## 3. Quy trình chuyển đổi từ PDF sang Web Song ngữ

### Bước 1: Quét cấu trúc chương & mục lục
- Đọc PDF outline (`doc.getOutline()`) và quét tiêu đề theo cỡ chữ để chốt bản đồ chương → tiểu mục (mỗi trang tiểu mục dài khoảng 5–15 trang sách gốc để đọc vừa tầm).

### Bước 2: Trích xuất chữ không mất dữ liệu (Lossless)
- Trích toàn bộ text kèm tọa độ `(x, y, h)` theo 2 cột (trái/phải) bằng `pdfjs-dist`, **không** lọc bỏ hộp phụ, chú thích hay bảng để đảm bảo không sót hộp *In the clinic* / *Example* / *Table* / *Case*.

### Bước 3: Trích xuất hình vẽ giữ nguyên nhãn gốc (Quan trọng)
- **Không** chỉ tách ảnh raster thô từ PDF (vì sách giáo khoa đặt nhãn chữ, đường chỉ dẫn, mũi tên và nhiều sơ đồ hoàn toàn ở lớp vector).
- **Cách chuẩn**: Render các trang chứa hình bằng `pdfjs-dist` + `@napi-rs/canvas` ở độ phân giải `scale = 2.0`, tạo bảng lưới tọa độ (contact sheets) để kiểm tra và cắt chính xác từng hình vào `site/public/figs/chXX/fig-X-Y.jpg` (đồng thời tự động nhân bản sang `site/public/figs-vi/chXX/fig-X-Y.jpg` nếu chưa có bản VI), sau đó kiểm tra lại bằng ảnh tổng hợp (verify sheet) đảm bảo **0 hình bị cắt mất nhãn chữ** và **0 hình dính chữ văn bản ngoài lề**.
- **Quy trình Việt hóa / thay ảnh thủ công sau này**:
  1. Mở `FIG_CATALOG.csv` (Excel) hoặc `site/.vitepress/data/fig-catalog.json` để lọc các ảnh có `VI_Status = pending`.
  2. Ghi đè ảnh đã Việt hóa (hoặc ảnh thay thế thủ công) vào đúng đường dẫn trong `site/public/figs-vi/chXX/fig-X-Y.jpg` (giữ nguyên tên file).
  3. Chạy `npm run sync-figs` (hoặc `npm run check`): hệ thống tự phát hiện hash khác ảnh gốc EN, đổi trạng thái sang `localized`, cập nhật cả `figs.json`, `fig-catalog.json` và `FIG_CATALOG.csv` — không phải sửa bất kỳ dòng Markdown nào!

### Bước 4: Dịch chuyên môn & biên soạn 1 file song ngữ
- Nguyên tắc dịch:
  - Giữ **nguyên văn tiếng Anh** sạch ở `<template #en>` (đã nối từ gạch nối xuống dòng, gộp cột đúng mạch).
  - Dịch **chuẩn thuật ngữ chuyên ngành tiếng Việt** ở `<template #vi>`, giữ thuật ngữ tiếng Anh quan trọng trong ngoặc đơn ngay sau từ Việt lần đầu hoặc chỗ then chốt để người học thấm từ vựng chuyên môn.
  - Bảng (Tables): Dùng bảng Markdown song ngữ (tiêu đề cột và thuật ngữ kèm song ngữ) đặt trọn chiều rộng cho dễ đối chiếu.
  - Hình vẽ: Đặt `<figure id="fig-X-Y">` (thêm `data-figs="X.Y X.YA X.YB"` nếu 1 ảnh chứa nhiều hình con), chú thích 2 dòng (`<strong>Fig. X.Y</strong> ...<br><strong>Hình X.Y</strong> ...`).
  - Bọc mọi chữ tham chiếu hình trong bài bằng `<FigRef figs="X.Y">...</FigRef>` ở cả 2 cột.
  - Frontmatter YAML luôn đặt chuỗi trong dấu ngoặc kép `"` nếu có dấu hai chấm `:` (vd: `description: "Chương 1: ..."`).

### Bước 5: Đồng bộ & kiểm tra tự động
- Chạy `npm run check` (gồm 3 bước tự động):
  1. `node ../_tools/sync-figs.mjs` — quét toàn bộ `site/ch*/*.md`, cập nhật `site/.vitepress/data/figs.json`.
  2. `vitepress build` — biên dịch tĩnh toàn trang, phát hiện lỗi Markdown/YAML/Vue.
  3. `node ../_tools/check-site.mjs` — kiểm tra 100% ảnh tồn tại, 100% mã `<FigRef>` khớp `figs.json`, 100% cặp `<Parallel>` cân bằng `#en`/`#vi`.

---

## 4. Quy chuẩn bổ sung cho Sách Toán & Khoa học có công thức (LaTeX)

**Tuyệt đối ưu tiên render công thức bằng LaTeX thay vì cắt ảnh**, vì công thức LaTeX sắc nét mọi độ phóng đại, tự đổi màu theo Dark/Light mode, copy/tìm kiếm được và dung lượng siêu nhẹ.

### 4.1. Cấu hình VitePress hỗ trợ LaTeX offline
1. Cài gói render toán học trong `site/`:
   ```powershell
   npm install -D markdown-it-mathjax3
   ```
   *(Hoặc dùng `markdown-it-katex` + CSS KaTeX cài cục bộ nếu muốn render siêu nhanh và hỗ trợ font KaTeX offline).*
2. Bật trong `site/.vitepress/config.mts`:
   ```ts
   export default defineConfig({
     markdown: {
       math: true
     },
     // ...
   })
   ```
3. Cú pháp viết trong bài song ngữ:
   - Công thức cùng dòng (inline): `$f(x) = \int_a^b g(t)\,dt$`
   - Công thức tách dòng (display): đặt `$$ ... $$` trên dòng riêng.
   - Chú ý ký tự `$` thường (tiền tệ) phải thoát bằng `\$`.

### 4.2. Quy trình trích xuất công thức từ PDF / OCR sang LaTeX
- **Tại sao không dùng raw `pdfjs-dist` text cho công thức?** Vì PDF tách tử số, mẫu số, chỉ số trên/dưới, dấu tích phân thành các ký tự rời theo tọa độ nên trích text thuần sẽ bị vỡ công thức.
- **Quy trình chuẩn cho sách Toán / Vật lý**:
  1. Render từng trang PDF ra ảnh PNG sắc nét (`scale = 2.0`, giống Bước 3 ở trên).
  2. Chuyển trang ảnh sang Markdown + LaTeX bằng một trong hai hướng:
     - **OCR chuyên toán mã nguồn mở (chạy máy cá nhân)**: **Marker** (`marker-pdf`), **MinerU**, **Nougat** (Meta), hoặc **Pix2Tex / RapidLaTeXOCR** (tự nhận diện chính xác cả công thức phức tạp, ma trận, hệ phương trình thành LaTeX chuẩn).
     - **AI Vision trực tiếp đọc trang ảnh**: dùng model AI đọc ảnh trang sách và xuất trực tiếp văn bản + LaTeX sạch theo từng cặp `<Parallel>` Anh–Việt (phù hợp khi vừa trích vừa dịch luôn từng chương).
  3. **Chỉ giữ dạng ảnh** cho hình vẽ hình học, đồ thị hàm số, sơ đồ minh họa; còn **toàn bộ phương trình, định lý, chứng minh, bảng biến thiên dạng ký hiệu** đều để LaTeX thuần.
  4. **Kiểm tra tự động cho sách Toán**: mở rộng `check-site.mjs` để kiểm tra cân bằng dấu `$` / `$$`, kiểm tra lỗi cú pháp `\frac`, `\begin{...}`/`\end{...}` khớp nhau, và xác nhận `vitepress build` biên dịch toán học không lỗi.

### 4.3. Quy ước dịch sách Toán song ngữ
- Giữ **nguyên ký hiệu biến, tập hợp và công thức LaTeX y hệt nhau** ở cả 2 cột `#en` và `#vi`.
- Các khung chuẩn dùng component `CalloutBox.vue` với `badge` phân màu rõ ràng:
  - `Definition · Định nghĩa`
  - `Theorem · Định lý` / `Lemma · Bổ đề` / `Corollary · Hệ quả`
  - `Proof · Chứng minh`
  - `Example · Ví dụ` / `Exercise · Bài tập`
