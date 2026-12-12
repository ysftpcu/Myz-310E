# Küçük Bir Dil Modelinde Fiziksel Boyut Temsili

İTÜ MYZ 310E (Machine Learning in Physics) dersi için mekanistik yorumlanabilirlik çalışması.

**Soru:** Qwen3-1.7B, iki niceliğin aynı fiziksel boyutta olup olmadığına karar verirken gerçek boyuta mı, yoksa birim sembollerinin yüzeysel benzerliğine mi bakıyor? Boyut bilgisi modelin içinde nerede temsil ediliyor ve karara nasıl taşınıyor?

*English summary: A mechanistic interpretability study of how Qwen3-1.7B judges whether two physical quantities share a dimension. Behavioural tests with counterfactual unit pairs, held-out-unit linear probes and single-position activation patching.*

## Ana bulgular

| Bulgu | Sayı |
|---|---|
| Aynı sembol (J + J) | %100 doğru |
| Farklı boyut (m + s) | %97 doğru |
| Aynı boyut, farklı birim adı (s + h, J + eV) | %12 doğru (iki soru kalıbı × iki seed'de %0–12) |
| Regresyon: aynı boyutun etkisi / ortak sembolün etkisi | +4,1 / +2,7 logit |
| Probe: görülmemiş birimlerde boyut sınıflandırma (15. katman) | %96 (rastgele model ve karıştırılmış etiket: ~%11) |
| Bilginin cevap pozisyonuna taşındığı katmanlar | 15–17 (17. katman attention: 0,55 geri kazanım) |
| Deney 2: düşünme modu açıkken genel doğruluk | %95 (doğrudan cevapta %50–61); farklı birim adında %80 (doğrudan %7–10) |
| Deney 2: boyutu M, L, T, I üsleriyle açıkça yazdırma | %21–24 doğru |
| Deney 3: sadece 8 boyutlu boyut alt uzayını "uzunluk" yapmak (m + kg → m + km yönünde) | %74 geri kazanım, 5. katman (rastgele alt uzay: %0) |
| Deney 3: boyut alt uzayı kg'de kalıp geri kalan km'den gelince | %61 geri kazanım (bilgi bu alt uzayın dışında da var) |
| Ölçek: sembol etkisi / boyut etkisi (regresyon) | 1.7B: 2,71 / 4,06 · 4B: 1,03 / 12,56 (sembol etkisi anlamlı değil) |
| Ölçek: m + km doğruluğu (0.6B / 1.7B / 4B) | %9 / %38 / %67 |
| Ölçek: probe en iyi doğruluk (0.6B / 1.7B / 4B) | %97 / %96 / %99 |
| Deney 4: tek sembollü birimlerde doğruluk (doğrudan / düşünme / probe kontrolcüsü) | %57 / %92 / %99 (probe: metin üretmeden, tek ileri geçiş; düşünme ~530 token) |
| Deney 4: tüm sorular (doğrudan / düşünme / hibrit) | %61 / %95 / %98 |

Özet: Model birimlerin boyutunu içeride neredeyse hatasız kodluyor, ama "aynı boyutta mı?" kararında sembol örtüşmesine de güçlü biçimde dayanıyor. Düşünme modu açıldığında aynı sorularda doğruluk %95'e çıkıyor; yani sorun bilginin yokluğu değil, doğrudan cevapta kullanılmaması.

Deney 2 notu: "Önce boyutları yaz" koşulunda (K2) cevapların 188/210'u metinden okunamadı ve logit'ten zorla alındı; bu koşul her soruya "evet" demeye kaydığı için (farklı boyutta %30) güvenilir sayılmamalı. Düşünme modunda zorla alınan cevap 11/210.

## Klasör yapısı

```
data/
  units.csv                     62 birim ve (M, L, T, I) boyut üsleri
  fewshot_prompt.txt            kullanılan prompt'un tam metni
presentation/
  sunum.pdf                     ders sunumu (11 slayt)
notebooks/
  MYZ310E_boyut_temsili.ipynb   Ana deney: davranış, regresyon, probe, activation patching
  MYZ310E_kontrol.ipynb         Kontrol: iki soru kalıbı × iki seed
  MYZ310E_deney2_dusunme.ipynb  Deney 2: düşünme modu ve boyutu doğrudan sorma
  MYZ310E_deney3_boyut_alt_uzayi.ipynb  Deney 3: boyut alt uzayına nedensel müdahale
  MYZ310E_ana_deney_0.6B.ipynb / _4B.ipynb  ana deneyin farklı model boyutlarıyla tekrarı
  MYZ310E_deney4_probe_kontrolcusu.ipynb  Deney 4: iç temsili okuyan birim kontrolcüsü (geliştirme önerisi)
results/
  ana_deney/                    F1–F6 figürleri, CSV'ler, summary.json
  kontrol_deneyi/               C1–C2 figürleri, CSV, control_summary.json
  ek_analiz/                    F7: SI öneki ve farklı birim adı ayrımı
  deney2/                       D1–D2 figürleri, model metinleri, deney2_summary.json
  deney3/                       E1–E2 figürleri, katman bazında sonuçlar, deney3_summary.json
  olcek/                        0.6B ve 4B sonuçları, S1–S2 karşılaştırma figürleri, olcek_ozet.csv
  deney4/                       P1–P2 figürleri, soru bazında sonuçlar, deney4_summary.json
scripts/
  onek_analizi.py               F7'yi behavior.csv'den yeniden üretir (GPU gerekmez)
```

## Çalıştırma

1. Notebook'u Google Colab'da aç.
2. Çalışma zamanı türünü GPU yap (T4 yeterli, L4 daha hızlı).
3. Tümünü çalıştır. Gerekli paketleri notebook kendisi kurar; model Hugging Face'ten hesapsız iner.

| Notebook | Süre (T4, yaklaşık) | Çıktı |
|---|---|---|
| Ana deney | 30 dk | `results.zip` |
| Kontrol | 5 dk | `kontrol.zip` |
| Deney 2 | 30 dk | `deney2.zip` |

Sonuçlar `SEED = 0` ile üretildi. Yerelde CPU'da kod testi için `MYZ_TEST=1` ortam değişkeni küçük, rastgele ağırlıklı bir Qwen3 modeline geçer; sayısal sonuçlar o modda anlamsızdır.

`F7` için:

```
pip install -r requirements.txt
python scripts/onek_analizi.py results/ana_deney/behavior.csv results/ek_analiz
```

## Yöntem kısaca

- **Model:** Qwen/Qwen3-1.7B, eğitim yapılmadan.
- **Ölçüm:** Few-shot prompt sonunda logit(" Yes") − logit(" No"). Few-shot'taki birimler (A, mA, K, mol, C) test kümesinde yok.
- **Veri:** 62 birim (34 tek sembol, 28 türetilmiş), 6 kategori × 160 soru. Doğru cevap birimlerin (M, L, T, I) üs vektörlerinden hesaplanır.
- **Probe:** İkinci birimin token'ında, her katmanda 9 sınıflı doğrusal sınıflandırıcı; birim-dışarıda-bırak doğrulaması, dengeli sınıf ağırlıkları.
- **Activation patching:** Temiz (m + km) ve bozuk (m + kg) prompt arasında tek bir (katman, pozisyon) aktivasyonu aktarılır; normalize geri kazanım raporlanır.
- **Güven aralıkları:** Birim çifti bazında küme bootstrap, %95.

## Kaynaklar

- Qwen Team (2025). *Qwen3 Technical Report.* arXiv:2505.09388. Model: https://huggingface.co/Qwen/Qwen3-1.7B
- Sasaki, Kamoda, Takahashi, Sato, Inui, Sakaguchi, Heinzerling (2026). *Language Models Compare Quantities Using Number-specific and Unit-specific Heuristics.* arXiv:2606.03982
- Wang ve ark. (2026). *CMPhysBench: A Benchmark for Evaluating Large Language Models in Condensed Matter Physics.* ICLR 2026. arXiv:2508.18124
- Meng, Bau, Andonian, Belinkov (2022). *Locating and Editing Factual Associations in GPT.* NeurIPS 2022. arXiv:2202.05262
- Heimersheim, Nanda (2024). *How to Use and Interpret Activation Patching.* arXiv:2404.15255
- Zhang, Nanda (2024). *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.* ICLR 2024
- Hewitt, Liang (2019). *Designing and Interpreting Probes with Control Tasks.* EMNLP-IJCNLP 2019. arXiv:1909.03368
- Belinkov (2022). *Probing Classifiers: Promises, Shortcomings, and Advances.* Computational Linguistics 48(1)

## Not

Kod ve sunum hazırlığında bir yapay zeka asistanından yardım alınmıştır. Deneylerin çalıştırılması ve sonuçların yorumu yazara aittir.

Yusuf Topcu · İTÜ Fizik Mühendisliği
