# Küçük Bir Dil Modelinde Fiziksel Boyut Temsili

İTÜ MYZ 310E (Machine Learning in Physics) dersi için mekanistik yorumlanabilirlik çalışması.

**Soru:** Qwen3-1.7B, iki niceliğin aynı fiziksel boyutta olup olmadığına karar verirken gerçek boyuta mı, yoksa birim sembollerinin yüzeysel benzerliğine mi bakıyor? Boyut bilgisi modelin içinde nerede temsil ediliyor, karara nasıl taşınıyor ve bu bilgi daha güvenilir bir birim kontrolü için kullanılabilir mi?

*English summary: A mechanistic interpretability study of how Qwen3 models judge whether two physical quantities share a dimension. The model encodes unit dimensions almost perfectly (held-out linear probe: 96–99%), yet its direct answers lean heavily on surface symbol overlap. Activation patching and subspace interventions show where and how the dimension signal reaches the answer. Thinking mode and larger models make better use of it. A probe that reads the dimension straight from the residual stream reaches 94 ± 2% balanced accuracy on single-symbol units (five seeds) with one forward pass, against 75 ± 2% for the model's direct answers. The probe still identifies 94–96% of units when whole unit families are held out (static word vectors: at most 77%), and the main results replicate in SmolLM2-1.7B.*

**Sunumlar:** [1. sunum (PDF)](presentation/presentation_1.pdf) · [2. sunum (PDF)](presentation/presentation_2.pdf)

## Özet

1. **Bilgi var:** Model birimlerin boyutunu içeride neredeyse hatasız tutuyor. Hiç görmediği birimlerde probe %96, rastgele model ve karıştırılmış etiketlerde ~%11.
2. **Ama doğrudan cevapta kullanılmıyor:** Karar sembol benzerliğine neredeyse boyut kadar bakıyor. Aynı boyutta ama adı farklı birimlerde (s + h, J + eV) doğruluk %12.
3. **Kullanıldığında karar ona dayanıyor:** Bilgi 15–17. katmanlarda cevaba taşınıyor. Sadece boyut alt uzayını değiştirmek cevabı %74 çeviriyor, aynı boyutta rastgele bir alt uzay %0.
4. **Akıl yürütme ve ölçek düzeltiyor:** Düşünme modunda doğruluk %61'den %95'e çıkıyor. 4B modelde sembolün etkisi istatistiksel olarak kayboluyor.
5. **Öneri:** Modelin iç temsilini okuyan bir birim kontrolcüsü. Tek sembollü birimlerde 5 seed ortalaması %94 ± 2 (doğrudan cevap %75 ± 2), metin üretmiyor. Üç model boyutunda da çalışıyor; görevi yapamayan 0.6B'de bile %96 (tek seed). Bileşik birimlerde sembolleri ayrı ayrı okuyup birleştiren sürüm yeni üretilmiş 120 eşitlikte %92,5 doğru ve bunlarda hiç yanlış "Evet" vermedi.
6. **Sağlamlık:** Tek kalıpla eğitilen kontrolcü altı farklı soru kalıbında %94–96, doğrudan cevap %61–78 (dengeli doğruluk). Aynı yöntem Llama mimarili SmolLM2-1.7B'de de çalışıyor (%89–96).
7. **Harf benzerliği değil:** m, km, cm gibi bütün bir birim ailesi eğitimden çıkarıldığında probe hâlâ %94–96 doğru. Sadece harflere bakan yöntem %6–20, sabit kelime vektörleri en fazla %77. Bilginin cevaba geçtiği yer SmolLM2'de de 15. katman.

## Katkılar ve etkisi

1. **Bilgi ile karar arasındaki farkın ölçülmesi.** Birim karşılaştırmasında boyut bilgisinin modelin içinde olduğu, ama doğrudan cevapta kullanılmadığı üç model boyutunda gösterildi (probe %96–99; aynı boyutlu tek sembollü birimlerde doğrudan cevap 0.6B %13, 1.7B %51, 4B %70).
2. **Karşıt örnekli veri tasarımı.** Boyut eşitliği ile sembol örtüşmesi veride birbirinden ayrıldı. Böylece "model neye bakıyor?" sorusu sayısal olarak cevaplanabildi (1.7B'de sembol etkisi boyut etkisinin ~2/3'ü, 4B'de anlamsız).
3. **Mekanizma ve nedensellik.** Boyut bilgisinin cevaba 15–17. katmanlarda, ağırlıklı olarak attention ile taşındığı ve kararı nedensel olarak etkilediği gösterildi. Birim kimliğinden ayrılmış bir boyut alt uzayını değiştirmek cevabı %74 çeviriyor, rastgele alt uzay %0.
4. **İçeriden okuma.** Modelin iç temsilinden boyut okuyan kontrolcü, tek sembollü birimlerde doğrudan cevaptan çok daha doğru (5 seed'de %94 ± 2'ye karşı %75 ± 2) ve metin üretmiyor. Birim denetimi için hazır kütüphaneler (ör. Pint) zaten var; kontrolcünün değeri, modelin cevabında kullanmadığı bilgiyi içinde taşıdığını göstermesi.

**Etkisi:** Küçük dil modellerinin fizik problemlerinde birim kontrolüne doğrudan güvenilmemeli. Daha güvenilir kontrol için ya model akıl yürütmeye zorlanmalı ya da modelin içindeki bilgi doğrudan okunmalı. İkincisi hem daha doğru hem çok daha ucuz. Model büyüdükçe doğrudan cevap iyileşiyor ama 4B'de bile kontrolcünün gerisinde kalıyor. Yöntem, modelin "bildiği ama kullanmadığı" bilgiyi bulup kullanılır hale getirmenin genel bir örneği.

## Deneyler

| Deney | Soru | Ana sonuç | Notebook | Sonuçlar |
|---|---|---|---|---|
| Ana deney | Karar boyuta mı, sembole mi dayanıyor? Bilgi nerede? | Sembol etkisi boyutun ~2/3'ü (+2,7 / +4,1 logit). Probe %96 (15. katman). Taşınma 15–17. katmanlarda, en çok 17. katman attention'ı (0,55). | `MYZ310E_boyut_temsili.ipynb` | `results/ana_deney` |
| Kontrol | Sonuç soru kalıbına mı bağlı? | İki kalıp × iki seed: farklı adlı birimlerde hep %0–12. | `MYZ310E_kontrol.ipynb` | `results/kontrol_deneyi` |
| Ek analiz | Önek (m–km) ile farklı ad (s–h) ayrımı | Önekte %61, farklı adda %12 (önek sonucu kalıba bağlı) | `scripts/onek_analizi.py` | `results/ek_analiz` |
| Deney 2 | Model bilgiyi kullanabiliyor mu? | Düşünme modu: %61 → %95, farklı adlı birimlerde %10 → %80. | `MYZ310E_deney2_dusunme.ipynb` | `results/deney2` |
| Deney 3 | Kararı boyut mu çeviriyor, birimin kimliği mi? | Boyut alt uzayı takası %74 (rastgele %0). Bilgi bu alt uzayın dışında da var (kimlik takası %61). | `MYZ310E_deney3_boyut_alt_uzayi.ipynb` | `results/deney3` |
| Ölçek | Model büyüyünce ne değişiyor? | Probe her boyutta %97–99. Sembol / boyut etkisi: 1.7B 2,7 / 4,1, 4B 1,0 / 12,6. 0.6B görevi yapamıyor. | `MYZ310E_ana_deney_0.6B.ipynb`, `_4B.ipynb` | `results/olcek` |
| Deney 4 · öneri | İç temsili okuyan kontrolcü işe yarar mı? | Tek sembollü birimlerde doğrudan %57, düşünme %92, **probe %99**. Hibrit (bileşik birimde düşünme modu): %98. | `MYZ310E_deney4_probe_kontrolcusu.ipynb` | `results/deney4` |
| Deney 4 · ölçek | Kontrolcü başka model boyutlarında da çalışıyor mu? | Evet. Tek sembollü birimlerde dengeli doğruluk, doğrudan / probe: 0.6B %56 / %96, 1.7B %74 / %99, 4B %85 / %99. 0.6B soruyu cevaplayamıyor ama iç temsili cevaplıyor. | `MYZ310E_deney4_0.6B.ipynb`, `_4B.ipynb` | `results/deney4_olcek` |
| Deney 5 | Bileşik birimler ve alışılmadık eşitlikler (N ile J·mol/mol·m, J ile kg·m²·Hz², s ile J/W) nasıl çözülür? | Sembolleri ayrı ayrı içeriden okuyup üsleri toplamak (A): alışılmadık eşitliklerde %90 (doğrudan %35, düşünme %85), yanlış "Evet" hiç yok. Son token'dan okuyan probe (B) %40, modelin önyargısını öğreniyor. A + düşünme modu kademeli: Deney 2'de %97, yarı token. | `MYZ310E_deney5_bilesik_ve_alakasiz.ipynb` | `results/deney5` |
| Deney 6 | Sonuçlar soru kalıbına, modele ve seçilen kurala bağlı mı? | Kontrolcü 6 kalıpta %94–96 (doğrudan %61–78), SmolLM2'de %89–96. 120 yeni bileşik eşitlikte A %92,5. Deney 5'teki kademeli kural **doğrulanmadı** (%86). | `MYZ310E_deney6_kaliplar.ipynb`, `_SmolLM2.ipynb` | `results/deney6`, `results/deney6_smollm2` |
| Deney 7 | Sonuçlar harf benzerliğine, seed'e, tek modele ya da kısa düşünme sınırına mı bağlı? | Aile-dışarıda probe %94–96 (kelime vektörü %77). 5 seed: kontrolcü %94 ± 2. Patching SmolLM2'de tekrarlandı. 4096 tokenle düşünme %96, A ile farkı anlamlı değil; kademeli kural %99. | `MYZ310E_deney7_saglamlik.ipynb` | `results/deney7` |

### Bazı figürler

| | |
|---|---|
| ![F2](results/ana_deney/F2_regression_coefficients.png) | ![F3](results/ana_deney/F3_probe_by_layer.png) |
| Karar: boyut ve sembol etkisi | Probe: boyut bilgisi her katmanda |
| ![F5](results/ana_deney/F5_transfer_curves.png) | ![E1](results/deney3/E1_dimension_vs_identity.png) |
| Bilginin cevaba taşınması (patching) | Boyut alt uzayına müdahale |
| ![S2](results/olcek/S2_regression_by_size.png) | ![P1](results/deney4/P1_checker_by_group.png) |
| Ölçek: sembol etkisi kayboluyor | Öneri: probe kontrolcüsü |
| ![P3](results/deney4_olcek/P3_checker_by_size.png) | ![U1](results/deney5/U1_composite_and_unusual.png) |
| Kontrolcü her model boyutunda | Bileşik birimler ve alışılmadık eşitlikler |
| ![R1](results/deney6/R1_phrasings.png) | ![R2](results/deney6/R2_new_composites.png) |
| Altı soru kalıbı | Yeni bileşik eşitlikler |
| ![V1](results/deney7/V1_family_out.png) | ![V2](results/deney7/V2_patching_two_models.png) |
| Hiç görülmemiş birim aileleri | Bilgi cevaba nerede geçiyor (iki model) |

## Sınırlılıklar

- Activation patching sadece modelin doğru cevapladığı 64 çiftte yapıldı. Mekanizma bulguları modelin başarılı olduğu durumları anlatıyor.
- Boyut bilgisi tek bir doğrusal alt uzayda değil, yedekli olarak tutuluyor (Deney 3, kimlik takası %61).
- Probe kontrolcüsü bileşik birimlere tutarlı biçimde genellenmiyor (N·m %100, J/s %22, W·s %0). Deney 5'teki ayrıştırma yöntemi (A) bunu kısmen çözüyor, ama aynı sembolü farklı konumlarda farklı okuyabiliyor: özdeş bileşik çiftlerde (N·m ile N·m) bile %83. Deney 5'te seçilen kademeli kural yeni sorularda 1024 tokenle A'dan iyi çıkmadı (Deney 6), 4096 tokenle çıktı (Deney 7); sınır sonradan değiştirildiği için bu bağımsız bir doğrulama değil.
- Probe eV'yi sistematik olarak voltaj okuyor (iki model ailesinde de). Kontrolcü bu yüzden eV ile mV'yi aynı boyutta sayıyor.
- Deney 2–6'daki düşünme modu 1024 token ile sınırlıydı. 4096 tokenle bileşik birimlerde A kadar doğru (Deney 7).
- Birim-dışarıda-bırak testi kolay: km çıkarılınca m eğitimde kalıyor ve harf benzerliği tek başına %76 yapıyor. Deney 4'teki %99 da tek seed'in sonucu; 5 seed ortalaması %94.
- Deney 2'deki "önce boyutları yaz" koşulunda (K2) cevapların 188/210'u metinden okunamadı. Bu koşul güvenilir sayılmamalı.
- Deney 6 dışındaki sonuçlar tek bir soru şablonu ailesiyle üretildi. Alt uzay müdahalesi SmolLM2'de, patching diğer kalıplarda tekrarlanmadı.

## Klasör yapısı

```
data/
  units.csv                 62 birim ve (M, L, T, I) boyut üsleri
  fewshot_prompt.txt        kullanılan prompt'un tam metni
notebooks/                  tüm deneyler (Colab'da çalışır)
presentation/
  presentation_1.pdf        1. sunum, 8 Aralık 2026
  presentation_2.pdf        2. sunum, 22 Aralık 2026
results/
  ana_deney/                F1–F6, davranış ve patching CSV'leri, summary.json
  kontrol_deneyi/           C1–C2, control_summary.json
  ek_analiz/                F7
  deney2/                   D1–D2, model metinleri, deney2_summary.json
  deney3/                   E1–E2, katman bazında sonuçlar
  olcek/                    0.6B ve 4B sonuçları, S1–S2, olcek_ozet.csv
  deney4/                   P1–P2, soru bazında sonuçlar
  deney4_olcek/             0.6B ve 4B'de kontrolcü, P3
  deney5/                   U1–U2, bileşik ve alışılmadık eşitlik sonuçları
  deney6/                   R1–R2, altı soru kalıbı ve yeni bileşik eşitlikler
  deney6_smollm2/           aynı deney, SmolLM2-1.7B-Instruct
  deney7/                   V1–V3, sağlamlık kontrolleri ve kelime vektörü karşılaştırması
scripts/
  onek_analizi.py           F7'yi behavior.csv'den yeniden üretir (GPU gerekmez)
  olcek_figurleri.py        S1, S2 ve P3'ü sonuç dosyalarından yeniden üretir (GPU gerekmez)
```

## Çalıştırma

1. Notebook'u Google Colab'da aç.
2. Çalışma zamanı türünü GPU yap. L4 önerilir, 4B notebook'ları için gerekli.
3. Tümünü çalıştır. Paketleri notebook kendisi kurar, model Hugging Face'ten hesapsız iner. Sonuçlar sonda zip olarak iner.

| Notebook | Süre (L4, yaklaşık) |
|---|---|
| Ana deney (1.7B) | 20 dk |
| Kontrol | 5 dk |
| Deney 2 | 30 dk |
| Deney 3 | 10–15 dk |
| Ana deney 0.6B / 4B | 15 / 40 dk |
| Deney 4 | 5 dk |
| Deney 5 | 10 dk |
| Deney 6 (Qwen3 / SmolLM2) | 15 / 8 dk |
| Deney 7 | 55 dk |

Deney 4–7 sorularını bu repodaki önceki sonuç dosyalarından okur. Yerelde CPU'da kod testi için `MYZ_TEST=1` ortam değişkeni küçük, rastgele ağırlıklı bir Qwen3 modeline geçer. Bu modda sayısal sonuçlar anlamsızdır.

```
pip install -r requirements.txt
python scripts/onek_analizi.py results/ana_deney/behavior.csv results/ek_analiz
python scripts/olcek_figurleri.py
```

## Yöntem kısaca

- **Model:** Qwen3-1.7B (ölçek için 0.6B ve 4B), eğitim ya da ince ayar yapılmadan.
- **Ölçüm:** Few-shot prompt sonunda logit(" Yes") − logit(" No"). Few-shot'taki birimler (A, mA, K, mol, C) test kümesinde yok.
- **Veri:** 62 birim (34 tek sembol, 28 türetilmiş), 6 kategori × 160 soru. Doğru cevap birimlerin (M, L, T, I) üs vektörlerinden hesaplanır.
- **Probe:** Birimin token'ında, her katmanda 9 sınıflı doğrusal sınıflandırıcı. Birim-dışarıda-bırak doğrulaması, dengeli sınıf ağırlıkları, rastgele model ve karıştırılmış etiket kontrolleri.
- **Activation patching:** Temiz (m + km) ve bozuk (m + kg) prompt arasında tek bir (katman, pozisyon) aktivasyonu aktarılır, normalize geri kazanım raporlanır.
- **Alt uzay müdahalesi:** 9 sınıf merkezinin yaydığı 8 boyutlu alt uzay. Müdahale edilen birimler bu alt uzayın hesabına katılmaz.
- **Güven aralıkları:** Bootstrap, %95.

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

Kod, analiz ve sunum hazırlığında bir yapay zeka asistanından yardım alınmıştır.

Yusuf Topcu · İTÜ Fizik Mühendisliği
