# PLAN_Q2: gói thực nghiệm bổ sung A–F (2026-12-20)

Mã: `experiments/q2_supplement.py`, cờ `--phase {topo,ablation,r_sens,ppi,timing,report}`, có `--dry-run`, chạy tiếp
được (bỏ qua việc đã có JSON `status: "ok"`). Kết quả thô: `results/explore/q2/`; tổng hợp: `results/paper/q2_supplement.json`
và `results/explore/Q2_SUPPLEMENT.md`. Không ghi vào `results/explore/final/`, `results/paper/summary.json`, `data/`.

Quy tắc NR của bài (E34) giữ nguyên: 5 phần rút lại, seed 51000, α = 0,02, sàn 0,5, CCM, compound Poisson (gamma,
lưới 400), EM 60 bước, P_FLOOR 1e-50. Không con số nào dưới đây được dùng để đổi NR.

## A. Tách BH và tỉ phần cạnh tranh (fresh3, ego_tw)

- Biến thể điểm (cùng p compound Poisson, cùng phủ gốc, cùng 5 lần chạy lại thuật toán trên phần rút lại):
  NR-Full = −log10 p_BH × π (điểm C của bài); NR-BH = −log10 p_BH; NR-COMP = −log10 p × π; RAWP = −log10 p.
  Bốn biến thể đều lấy ngưỡng bằng 5 phần rút lại, α = 0,02, sàn 0,5.
- Đối chiếu: FT-1.3 (ngưỡng cố định 1,301 trên điểm C), FN-Full (ngưỡng của E34 từ 2 null CCM, α = 0,025, dùng lại).
- Đồ thị: fresh3 100 mạng + 12 null + 25 pn0.2 + 25 pn0.5; ego_tw 100 mạng + 25 null + 25 pn0.2 + 25 pn0.5 (mẫu E36).
  Phủ gốc lấy từ bản ghi E34/E36 (cùng đồ thị, cùng thuật toán); mạng nào E34 không có bản ghi ok thì chạy lại thuật toán.
- Kiểm tra tái tạo: NR, RAWP, FT-1.3, FN, FT-0.5 phải trùng ngưỡng và danh sách thêm của E34. Chạy thử trên 1 mạng
  fresh3 (infomap, clusterone) đã trùng hoàn toàn.
- Đo: ONMI, ONF1, Omega, Average F1 (Twitter chấm trên đỉnh có nhãn), FDP_add, số mức thuộc thêm, t* trung vị [IQR],
  tỉ lệ đỉnh null bị thêm, thời gian từng bước (đo trong lượt chạy 5 tiến trình, không phải giao thức đo thời gian).
- Kiểm định: Wilcoxon hai phía theo mạng, BH trên 36 so sánh mỗi bộ (6 cặp × 6 thuật toán), q = 0,05; CI bootstrap
  10 000 lần (seed 2051). Cặp: NR-Full − NR-BH, NR-Full − NR-COMP, NR-BH − RAWP, NR-COMP − RAWP, NR-Full − FT-1.3,
  NR-Full − FN-Full. Báo cáo nguyên trạng, kể cả khi NR-Full không hơn.

## B. Những gì phần rút lại 20% giữ nguyên (trong lượt A, chỉ trên mạng gốc)

Mỗi phần F_k: ONMI và Average F1 giữa A(G) và A(G_k) thu về V \ F_k (cụm ≥ 2 đỉnh); tỉ lệ số cộng đồng hợp lệ;
độ lệch tương đối của bậc và strength trung bình trên V \ F_k; Spearman của σ(u, C) trên V \ F_k cho các cặp cộng đồng
khớp Jaccard ≥ 0,5 (ô có ít nhất một điểm > 0); ONMI của thuật toán so với nhãn trên V \ F_k, đồ thị gốc và đồ thị phần.
Trung vị [IQR] theo thuật toán và chế độ (μ_t; μ_w). Chỉ mô tả.

## C. Độ nhạy theo tỉ lệ rút lại (fresh2, replicate 1)

- c1, ngân sách cố định 5 lần chạy lại: r ∈ {0,05; 0,10; 0,20; 0,25; 0,50}, mỗi lần một tập ngẫu nhiên round(r·n) đỉnh
  (seed [52000, crc32(mạng), seed phân hoạch, chỉ số r]).
- c2, phân hoạch rời K ∈ {20, 10, 5, 4, 2}; seed 0 dùng rng(51000) như NR, nên K = 5, seed 0 phải cho lại ngưỡng D của E34.
- 3 seed phân hoạch (0, 1, 2) trên mạng gốc; FAR trên pn0.2 (seed E34 cho pn0.2) với seed 0.
- Để nhanh, điểm trên đồ thị phần chỉ tính ở các hàng bị rút lại (`c_scores_rows`); đã thử: khác bản đầy đủ < 1e-13.
- Số mạng: 25 (cả 5 chế độ × 5 kiểu chồng lấn) hoặc 10 (2 mỗi chế độ, chọn ngẫu nhiên seed "q2-rsens"); chờ người dùng chọn.
- Chỉ mô tả. fresh2 đã dùng trong quá trình phát triển.

## D. Mạng protein

- BM3 (Collins 2007, Gavin 2006, Krogan 2006 core và extended; có trọng số; bộ dữ liệu ClusterONE) đã dùng trong bài DOT-CCM trước
  [11]: phải dẫn [11]. Nhãn: CYC2008 (chính), MIPS, SGD. Chấm trên các protein có nhãn.
- BioGRID (`data_extra/ppi_dev`) KHÔNG có trọng số (mọi trọng số = 1) và đã dùng để phát triển phương pháp: chỉ mô tả.
- Quy tắc: Base, FT-0.5, FT-1.3, FN, NR, FRAC, RAWP, NR-BH, NR-COMP, NR-Joint, FIT, CAS, CAS+, OSLOM-R, OSLOM-R+NR
  (tỉ lệ null của OSLOM-R+NR báo cả hai cách: chỉ bước NR và so với phủ gốc).
- Null: CCM toàn phần, seed [63000, crc32(mạng), lần lặp]; pn0.2 seed [41000, crc32(mạng), 20, lần lặp].
  Số lần lặp chờ người dùng chọn (bản yêu cầu: 10 và 20).

## E. Kiểm định kết hợp số cạnh và trọng số (thăm dò)

- p_d(u, C) = P{Poisson(Λ_d) ≥ T_d}, T_d = |N(u) ∩ C|, Λ_d = Σ_{v ∈ C} −ln(1 − p_uv), p_uv = min(1, d_u d_v / D),
  −ln(1 − p) lấy 700 khi p = 1, cộng 1e-12. NR-Joint: max(p_w, p_d) → BH theo đỉnh → × π, ngưỡng 5 phần như NR.
  Phụ: trung bình nhân √(p_w p_d) (không phải p-value hợp lệ) và π không trọng số.
- Kiểm tra trước trên tune2 (25 mạng). tune2 KHÔNG có chế độ (0,2; 0,4) hay (0,4; 0,2): mọi chế độ có μ_w ≤ μ_t,
  nên chỉ kiểm được rằng NR-Joint không làm hỏng các chế độ đó.
- fresh3 là nơi đã tìm ra lỗi ở (0,2; 0,4) (E34_EXTRA), nên mọi số của E trên fresh3 là làm sau, chỉ để thăm dò.
  Muốn kiểm chứng độc lập phải sinh lô LFR mới có (0,2; 0,4); việc đó cần người dùng đồng ý riêng.
- Điểm của E được tính chung trong lượt A (cùng các lần chạy lại), không tốn thêm lần chạy thuật toán nào.

## F. Thời gian

- Phân rã từng bước của NR (phát hiện gốc, phát hiện 5 phần, rút lại, CCM + κ, compound Poisson, BH, EM) trên 26 mạng
  của lượt đo trước (10 fresh3, 10 Twitter, 6 N = 5000), mỗi lần một lượt, 1 luồng, máy rảnh, CLOCK_MONOTONIC_RAW.
- Song song thật: 5 phần đưa vào ProcessPoolExecutor; mỗi phần dùng rng riêng [51000, 0, f] nên đồ thị phần khác lượt
  tuần tự. Số tiến trình ở N = 5000 chờ người dùng chọn (giới hạn bộ nhớ đã biết: khoảng 2 việc N = 5000 cùng lúc).
- Chạy sau cùng, khi không còn việc nào khác.

## Thứ tự và ước tính (--dry-run, 5 tiến trình)

topo tune2 ≈ 1,2 giờ → ablation ≈ 9,1 giờ → r_sens (25 mạng ≈ 25,8 giờ; 10 mạng ≈ 10,8 giờ) → ppi (10/20 lần lặp
≈ 55,7 giờ chưa tính BioGRID; 3/5 lần lặp ≈ 16,2 giờ) → timing ≈ 14 giờ máy rảnh.

## Dữ liệu đã xem trước khi viết kế hoạch

E34, E34_EXTRA, E35, E36 và các số mô tả tính ngày 2026-12-20 (t* của NR, phân bố phần thêm của DANMF, mức giữ ONMI khi
rút lại 20%/50%); hai job thử trên 1 mạng fresh3 (infomap, clusterone).

## Quyết định phạm vi (2026-12-20, 16:50)

Chỉ chạy Bước 1 (kiểm tra trước trên tune2) và Bước 2 (A, B và điểm E trên fresh3 và
Twitter), rồi xuất `Q2_SUPPLEMENT.md` và `results/paper/q2_supplement.json`. C, D và F không chạy: không sinh lô LFR mới,
không chạy BM3 hay BioGRID, không đo thời gian. Mã của C, D, F vẫn nằm trong script nhưng không có kết quả nào của các
phần này; báo cáo ghi rõ phạm vi.
