# Writes references.bib: the arXiv entries from the arXiv API (title, authors, first date, latest version), the rest by hand.
# Thirteen titles are recapitalized (CASE). An entry with a venue is printed as "Title. In Venue, year. arXiv:id" with the venue's year,
# and one without as "Title. arXiv:id, year" with the year of its first arXiv version.
# Usage (repo root): python paper/make_bib.py
import datetime, os, re, time, urllib.request, xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ARXIV = {  # key: (arXiv id, venue as stated on the venue page or the arXiv comment, or '')
    'yao2026emergence': ('2610.33299', 'EMNLP 2026'), 'arora2026neuron': ('2601.22594', 'ICML 2026'),
    'gao2026weightsparse': ('2511.13653', 'ICML 2026'), 'tigges2024circuits': ('2407.10827', 'NeurIPS 2024'),
    'voita2024neurons': ('2309.04827', 'Findings of ACL 2024'), 'han2026plasticity': ('2602.11137', 'ICML 2026'),
    'evolm2025': ('2506.16029', 'NeurIPS 2025'), 'wen2025fantastic': ('2509.02046', 'ICLR 2026'),
    'barez2026survey': ('2611.08438', ''), 'biderman2023pythia': ('2304.01373', 'ICML 2023'),
    'vanderwal2025polypythias': ('2503.09543', 'ICLR 2025'), 'andriushchenko2023sgd': ('2210.05337', 'ICML 2023'),
    'jermyn2022monosemanticity': ('2211.09169', ''), 'elhage2022toy': ('2209.10652', ''),
    'varma2023grokking': ('2309.02390', ''), 'nanda2023progress': ('2301.05217', 'ICLR 2023'),
    'conmy2023acdc': ('2304.14997', 'NeurIPS 2023'), 'syed2024eap': ('2310.10348', 'BlackboxNLP 2024'),
    'hanna2024faith': ('2403.17806', 'COLM 2024'), 'mueller2025mib': ('2504.13151', 'ICML 2025'), 'meloux2025everything': ('2502.20914', 'ICLR 2025'),
    'kulkarni2026geometry': ('2602.20433', 'ICML 2026'), 'chen2023collapse': ('2306.04251', 'NeurIPS 2023'),
    'dangelo2024weightdecay': ('2310.04415', 'NeurIPS 2024'), 'loshchilov2019decoupled': ('1711.05101', 'ICLR 2019'),
    'olmo2025two': ('2501.00656', ''), 'penedo2024fineweb': ('2406.17557', 'NeurIPS 2024 Datasets and Benchmarks Track'), 'su2024roformer': ('2104.09864', 'Neurocomputing 2024'),
    'zhang2019rmsnorm': ('1910.07467', 'NeurIPS 2019'), 'shazeer2020glu': ('2002.05202', ''), 'ainslie2023gqa': ('2305.13245', 'EMNLP 2023'),
    'vaswani2017attention': ('1706.03762', 'NeurIPS 2017'), 'bird2025axis': ('2505.13471', 'ICLR 2025 Workshop on Representational Alignment'), 'park2025outlier': ('2506.19697', 'ACL 2025'),
    'liu2025moonlight': ('2502.16982', ''), 'beyondoutliers2026': ('2509.23500', 'ICLR 2026'), 'zhang2024patching': ('2309.16042', 'ICLR 2024'),
    'kramar2024atp': ('2403.00745', ''), 'barsbey2025large': ('2507.17748', 'ICCV 2025'), 'sadrtdinov2024large': ('2410.22113', 'NeurIPS 2024'),
    'galanti2022rank': ('2206.05794', ''), 'elimadi2026threshold': ('2609.35890', ''), 'zhang2022opt': ('2205.01068', ''),
    'touvron2023llama2': ('2307.09288', ''), 'grattafiori2024llama3': ('2407.21783', ''), 'biderman2026position': ('2606.06533', 'ICML 2026'),
    'linzen2016assessing': ('1611.01368', 'TACL 2016'), 'crossfamily2026': ('2605.08853', 'ICML 2026 Workshop on Mechanistic Interpretability'), 'ruan2026muon': ('2606.09658', ''),
    'gurnee2024universal': ('2401.12181', 'TMLR 2024'), 'gu2025sinks': ('2410.10781', 'ICLR 2025'), 'makelov2024illusion': ('2311.17030', 'ICLR 2024'),
    'jha2026spectral': ('2605.21803', ''), 'shilov2026communities': ('2611.23112', ''), 'kim2025entropy': ('2410.01380', 'ICLR 2025'),
    'dravid2026selectivity': ('2606.03990', 'NeurIPS 2026'), 'szablewski2026lottery': ('2607.01033', 'ICML 2026 Workshop on Mechanistic Interpretability'), 'hanna2023greater': ('2305.00586', 'NeurIPS 2023'),
    'sager2026grokking': ('2611.19477', ''), 'devarda2026axes': ('2611.26920', ''), 'shabalin2026disguise': ('2610.24521', ''),
    'merity2017pointer': ('1609.07843', 'ICLR 2017'), 'zhong2023clock': ('2306.17844', 'NeurIPS 2023'), 'he2024outlier': ('2405.19279', 'NeurIPS 2024'),
    'kaul2025attention': ('2410.17174', 'ICLR 2025'), 'bali2026stability': ('2602.16740', 'ICML 2026'), 'luo2025sparsing': ('2411.02335', 'ICML 2025'),
    'meloux2026variance': ('2510.00845', 'ICML 2026'), 'sellam2022multiberts': ('2106.16163', 'ICLR 2022'),
    'zhang2025rotation': ('2410.19964', 'NeurIPS 2025'),
}
HAND = r'''
@misc{radford2019language,
  title   = {{Language Models Are Unsupervised Multitask Learners}},
  author  = {Radford, Alec and Wu, Jeffrey and Child, Rewon and Luan, David and Amodei, Dario and Sutskever, Ilya},
  howpublished = {OpenAI technical report},
  year    = {2019},
  checked = {the report's title page; used for the GPT-2 tokenizer}
}

@inproceedings{ning2026hyperparameters,
  title   = {{On the Effect of Hyperparameters in Language Modeling for Computational Linguistics}},
  author  = {Ning, Ruoxi and Zhu, Yongpeng and Zeng, Qingcheng and Kuribayashi, Tatsuki and Shi, Freda},
  booktitle = {ACL},
  year    = {2026},
  note    = {\href{https://aclanthology.org/2026.acl-long.1939/}{aclanthology.org/2026.acl-long.1939}},
  checked = {the ACL Anthology page and its .bib on 2026-12-02 (title, authors, pages 41863--41880); abstract read}
}

@misc{anon2026optimizer,
  title   = {{The Optimizer Is an Uncontrolled Variable in Sparse Autoencoder Evaluation}},
  author  = {Anonymous},
  howpublished = {Submission to ICLR 2027},
  year    = {2026},
  note    = {\href{https://openreview.net/forum?id=x1s8c7gC2C}{openreview.net/forum?id=x1s8c7gC2C}},
  checked = {the OpenReview record (search API) on 2026-12-02: title, venue "ICLR 2027 Conference Submission", abstract read; under review, authors not public}
}

@misc{anon2026readouts,
  title   = {{Same Task Performance, Different Intervention Readouts Across Training Runs}},
  author  = {Anonymous},
  howpublished = {Submission to ICLR 2027},
  year    = {2026},
  note    = {\href{https://openreview.net/forum?id=b6XZ4N7a1t}{openreview.net/forum?id=b6XZ4N7a1t}},
  checked = {the OpenReview record (search API) on 2026-12-02: title, venue "ICLR 2027 Conference Submission", abstract read; under review, authors not public}
}

@misc{elhage2023privileged,
  title   = {{Privileged Bases in the Transformer Residual Stream}},
  author  = {Elhage, Nelson and Lasenby, Robert and Olah, Christopher},
  howpublished = {Transformer Circuits Thread},
  year    = {2023},
  note    = {\href{https://transformer-circuits.pub/2023/privileged-basis/index.html}{transformer-circuits.pub/2023/privileged-basis}},
  checked = {the page, read on 2026-11-14: Adam's per-coordinate normalizers as the provisional cause; no learning-rate experiment}
}
'''
NAMES = {'Loubna Ben allal': 'Ben Allal, Loubna', 'Leandro Von Werra': 'von Werra, Leandro',  # names the arXiv record miswrites
         'Max Muller-Eberstein': r'M{\"u}ller-Eberstein, Max',  # as at ICLR 2025
         'Maxime Méloux': r"M{\'e}loux, Maxime"}  # written so that it sorts as Meloux
JOURNALS = ('TMLR', 'TACL', 'Neurocomputing')  # venues printed as journals; the others are printed as proceedings
CASE = {  # titles whose capitalization on arXiv differs from the rest of the list, set like the rest
    'devarda2026axes': 'Partially Canonical Axes in Large Language Model Representations',
    'gao2026weightsparse': 'Weight-Sparse Transformers Have Interpretable Circuits',
    'hanna2023greater': 'How Does GPT-2 Compute Greater-Than?: Interpreting Mathematical Abilities in a Pre-Trained Language Model',
    'kramar2024atp': 'AtP*: An Efficient and Scalable Method for Localizing LLM Behaviour to Components',
    'nanda2023progress': 'Progress Measures for Grokking via Mechanistic Interpretability',
    'varma2023grokking': 'Explaining Grokking Through Circuit Efficiency',
    'sager2026grokking': 'Grokking Can Be Steered: Selecting Desirable Solutions by Choice of Learning Rule',
    'shilov2026communities': 'Large-Scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models',
    'zhang2022opt': 'OPT: Open Pre-Trained Transformer Language Models',
    'vanderwal2025polypythias': 'PolyPythias: Stability and Outliers Across Fifty Language Model Pre-Training Runs',
    'kim2025entropy': 'Knowledge Entropy Decay During Language Model Pretraining Hinders New Knowledge Acquisition',
    'makelov2024illusion': 'Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching',
    'voita2024neurons': 'Neurons in Large Language Models: Dead, N-Gram, Positional'}
ids = [v[0] for v in ARXIV.values()]
got = {}
for i in range(0, len(ids), 25):
    url = 'http://export.arxiv.org/api/query?max_results=100&id_list=' + ','.join(ids[i:i + 25])
    root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read()); ns = {'a': 'http://www.w3.org/2005/Atom'}
    for e in root.findall('a:entry', ns):
        full = e.find('a:id', ns).text.rsplit('/', 1)[-1]; base, ver = re.match(r'(.+?)(v\d+)$', full).groups()
        got[base] = dict(title=' '.join(e.find('a:title', ns).text.split()), ver=ver, first=e.find('a:published', ns).text[:10], last=e.find('a:updated', ns).text[:10],
                         authors=[a.find('a:name', ns).text for a in e.findall('a:author', ns)])
    time.sleep(3)
today, out = datetime.date.today().isoformat(), ['% The works the paper cites. arXiv entries are written by make_bib.py from the arXiv API (title, authors, dates, latest',
              '% version; `checked`). Venues are those stated on the venue pages, the ACL Anthology, or OpenReview. An entry with a venue has', '% the year of the venue, and one without has the year of its first arXiv version.', '']
def name(a):
    """Last, First: particles in lower case go with the last name; a group ("Team OLMo") is kept whole."""
    if a in NAMES: return NAMES[a]
    parts = a.split()
    if len(parts) == 1 or parts[0] == 'Team': return '{' + a + '}'
    i = next((j for j in range(1, len(parts) - 1) if parts[j][0].islower()), len(parts) - 1)
    return f'{" ".join(parts[i:])}, {" ".join(parts[:i])}'
esc = lambda s: s.replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('#', r'\#')
for key, (aid, venue) in ARXIV.items():
    g = got[aid]; au = g['authors']; assert CASE.get(key, g['title']).lower() == g['title'].lower(), key; g['title'] = CASE.get(key, g['title']); authors = ' and '.join(name(a) for a in au[:12]) + (' and others' if len(au) > 12 else '')
    link, year = rf'\href{{https://arxiv.org/abs/{aid}}}{{arXiv:{aid}}}', re.findall(r'(?:19|20)\d\d', venue)[-1] if venue else g['first'][:4]
    where = re.sub(r' (?:19|20)\d\d', '', venue)  # "NeurIPS 2024 Datasets and Benchmarks Track" -> "NeurIPS Datasets and Benchmarks Track"
    kind, place = ('misc', f'  howpublished = {{{link}}},') if not venue else ('article', f'  journal = {{{where}}},') if where in JOURNALS else ('inproceedings', f'  booktitle = {{{where}}},')
    out += [f'@{kind}{{{key},', f'  title   = {{{{{esc(g["title"])}}}}},', f'  author  = {{{esc(authors)}}},', place, f'  year    = {{{year}}},'] + ([f'  note    = {{{link}}},'] if venue else []) + [
            f'  checked = {{arXiv:{aid}{g["ver"]}, {g["first"]}' + (f' ({g["ver"]}: {g["last"]})' if g['ver'] != 'v1' else '') + f'; arXiv API on {today}' + (f'. {venue}' if venue else '') + '}', '}', '']
open(os.path.join(HERE, 'references.bib'), 'w').write('\n'.join(out) + HAND.lstrip('\n'))
for key, (aid, _) in ARXIV.items(): print(key, aid, got[aid]['first'], '|', got[aid]['title'][:70], '|', got[aid]['authors'][0], len(got[aid]['authors']))
