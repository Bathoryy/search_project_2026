from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak, Image


def create(result, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest = Path(destination)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='SmallText', fontSize=8, leading=10, spaceAfter=5))
    story = []
    test = result['test']
    meta = result['metadata']
    cfg = meta['config']
    def p(value, style='BodyText'):
        story.append(Paragraph(escape(str(value)), styles[style]))
    def title(value):
        p(value, 'Title')
    def h(value):
        p(value, 'Heading2')
    def table(headers, rows, widths=None):
        data = [[Paragraph(escape(str(x)), styles['SmallText']) for x in row] for row in [headers]+rows]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce5ef')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#24415f')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f2f5f8')]),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
        story.extend([t,Spacer(1,8)])
    def page():
        story.append(PageBreak())
    def f(x):
        return f'{x:.4f}'
    title('ResearchSearch')
    p('Hybrid academic search over arXiv abstracts', 'Heading2')
    if meta['fixture']:
        p('SYNTHETIC TEST ONLY. NOT A PROJECT RESULT.', 'Heading2')
    p(f"Corpus: {meta['document_count']:,} documents; benchmark: {meta['query_count']} queries; seed: {cfg['seed']}.")
    h('Problem and data')
    p('The service retrieves relevant scientific articles from titles and abstracts. The corpus is a deterministic sample of arXiv articles first submitted in 2010-2025 with at least one of cs.LG, cs.CL, cs.IR, cs.AI, cs.CV, cs.NE, stat.ML, cs.RO, cs.SD, cs.MM. The automated benchmark contains proposed queries and pooled LLM relevance judgments, not independent human ground truth.')
    h('Architecture')
    selected=result.get('selection',{})
    fig,ax=plt.subplots(figsize=(7,2.1)); ax.set_xlim(0,10); ax.set_ylim(0,4); ax.axis('off')
    boxes=[(0.9,2,'Query'),(3.0,3.0,'BM25'),(3.0,1.0,'Dense / ANN'),(5.2,2,'Fusion'),(7.2,2,'Cross-encoder'),(9.2,2,'Top-k')]
    for x,y,label in boxes: ax.text(x,y,label,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.5',fc='#e3edf6',ec='#345574'))
    for a,b in [(0,1),(0,2),(1,3),(2,3),(3,4),(4,5)]:
        x,y,_=boxes[a]; u,v,_=boxes[b]; ax.annotate('',xy=(u-.65,v),xytext=(x+.65,y),arrowprops=dict(arrowstyle='->',color='#345574'))
    fig.tight_layout(); arch=dest.parent/'architecture.png'; fig.savefig(arch,dpi=150); plt.close(fig)
    story.append(Image(str(arch),width=470,height=141))
    p('Selected encoder: '+str(cfg.get(selected.get('encoder','encoder'),cfg['encoder'])['model_name'])+'; lexical: '+str(selected.get('lexical','baseline'))+'; fusion: '+str(selected.get('fusion','rrf'))+'; rerank depth: '+str(selected.get('depth',cfg['search']['depth']))+'; nprobe: '+str(selected.get('nprobe',cfg['ann']['nprobe']))+'.','SmallText')
    h('Evaluation protocol')
    p('CP2 is measured on the initial BM25 pool before any neural search. The final pool combines top documents from all frozen test systems. Relevance 0 = unrelated, 1 = partial, 2 = direct. The final configuration is selected sequentially on dev and frozen before test judgments. Dev stage scores share a pool within each stage, not necessarily across stages. Unjudged documents are treated as zero for metric calculation; Judged@10 tracks coverage.')
    h('Formula variants')
    p('BM25: log(1+(N-df+0.5)/(df+0.5)), unique query terms; baseline k1=1.2, b=0.75. Title variant adds a separately scored title field. Dense: normalized dot product. RRF: sum 1/(c+rank); convex: min-max score fusion. Adaptive weight uses mean normalized IDF. nDCG gain 2^rel-1; AP/MRR use rel>0 at depth 100; ANN ADC uses squared L2. SPLADE uses masked max log(1+ReLU(logit)), top-128/64; ColBERT uses token MaxSim.', 'SmallText')
    page()
    title('Retrieval quality')
    initial = result.get('initial_baseline', {})
    if initial:
        p('Initial BM25 checkpoint: '+', '.join(f'{k}={f(v)}' for k,v in initial.items()))
    table(['System','nDCG@10','MAP@100','MRR@100','Recall@10','Judged@10','p95 ms'],[[n,f(r['ndcg@10']),f(r['ap']),f(r['rr']),f(r['recall@10']),f(r['judged@10']),f"{r['p95_ms']:.1f}"] for n,r in test['table'].items()],[90,65,65,65,65,70,60])
    best=max(test['table'],key=lambda n:test['table'][n]['ndcg@10'])
    p(f"Highest observed test nDCG@10: {best} ({f(test['table'][best]['ndcg@10'])}). This is a descriptive comparison, not a new selected model.")
    sig=test['significance']
    h('Paired significance')
    p(f"Final minus BM25 mean nDCG@10 difference: {f(sig['delta'])}; two-sided paired sign-flip p-value: {f(sig['p_value'])}; 95% query bootstrap interval: [{f(sig['ci95'][0])}, {f(sig['ci95'][1])}].")
    p('The significance test concerns differences on these pooled proxy labels. It does not establish human-perceived relevance or equivalence when the test is non-significant.')
    fig,ax=plt.subplots(figsize=(7,2.7))
    ax.barh(list(test['table']),[r['ndcg@10'] for r in test['table'].values()]);ax.set_xlim(0,1);ax.set_xlabel('nDCG@10');fig.tight_layout()
    chart=dest.parent/'retrieval.png';fig.savefig(chart,dpi=130);plt.close(fig)
    story.append(Image(str(chart),width=420,height=162))
    page()
    title('Ablations and development experiments')
    table(['Ablation','Reference','Variant','Delta nDCG@10'],[[n,r['reference'],r['variant'],f(r['delta_ndcg@10'])] for n,r in test['ablations'].items()],[150,105,125,100])
    p('Delta is variant minus reference; negative means the removed or replaced component helped in this comparison. The exact-vs-ANN pair isolates the approximate index in the reranked hybrid cascade.')
    if 'tuning' in result:
        b=result['tuning']['bm25']; winner=max(b,key=lambda n:b[n]['ndcg@10']); p(f'BM25 grid: {len(b)} variants; best dev variant {winner} (nDCG@10 {f(b[winner]["ndcg@10"])}). Complete sweep in results.json.','SmallText')
    h('Fusion and reranking on dev')
    table(['Fusion (top five dev)','nDCG@10'],[[n,f(r['ndcg@10'])] for n,r in sorted(result['fusion_dev'].items(),key=lambda x:-x[1]['ndcg@10'])[:5]],[250,230])
    table(['Rerank depth','nDCG@10','p95 ms'],[[n,f(r['ndcg@10']),f"{r['p95_ms']:.1f}"] for n,r in result.get('reranking_latency_dev',result['reranking_dev']).items()],[160,160,160])
    if 'encoder_dev' in result:
        h('Encoder comparison on dev')
        table(['Encoder','nDCG@10'],[[n,f(r['ndcg@10'])] for n,r in result['encoder_dev'].items()],[250,230])
    if 'judge_audit' in result:
        a=result['judge_audit']; p(f"Second LLM audit: {a['sample_size']} pairs; exact agreement {a['agreement']:.3f}; quadratic kappa {a['quadratic_kappa']}. Primary labels unchanged; audit is not human validation.",'SmallText')
    h('Query-type slices')
    table(['Type','BM25','Dense','Final'],[[n,f(r['bm25']['ndcg@10']),f(r['dense']['ndcg@10']),f(r['final']['ndcg@10'])] for n,r in test['by_type'].items()],[180,100,100,100])
    page()
    title('Approximate nearest-neighbor search')
    p('Exact top-10 overlap is distinct from relevance recall. Work counts scanned vectors, memory counts index arrays only, latency excludes query encoding. IVF-PQ uses residual codebooks; the same query vectors are used for each index.')
    table(['Index','Probe','Recall@10','Scan %','MiB','p95 ms'],[[r['index'],str(r['nprobe']),f(r['ann_recall@10']),f"{100*r['work_fraction']:.1f}",f"{r['index_array_bytes']/2**20:.2f}",f"{r['p95_ms']:.2f}"] for r in result['ann_test'] if r['nprobe'] is None or r['nprobe'] in (1,8,16,64,selected.get('nprobe'))],[85,65,85,80,85,80])
    fig,ax=plt.subplots(figsize=(6.8,2.35))
    for n in ('flat','ivf','pq','ivfpq'):
        rows=[r for r in result['ann_test'] if r['index']==n]
        ax.plot([r['work_fraction'] for r in rows],[r['ann_recall@10'] for r in rows],'o-',label=n)
    ax.set_xlabel('Fraction of vectors scanned');ax.set_ylabel('ANN Recall@10');ax.legend();fig.tight_layout();chart=dest.parent/'ann.png';fig.savefig(chart,dpi=130);plt.close(fig)
    story.append(Image(str(chart),width=460,height=159))
    if result.get('ann_extended'):
        page(); title('Index scaling and compression')
        extended=result['ann_extended']; scale=[r for r in extended if r['study']=='scaling' and (r['index'] in ('flat','pq') or r['nprobe']==selected.get('nprobe',cfg['ann']['nprobe']))]
        table(['Documents','Index','Recall@10','MiB','p95 ms'],[[r['documents'],r['index'],f(r['ann_recall@10']),f"{r['index_array_bytes']/2**20:.2f}",f"{r['p95_ms']:.2f}"] for r in scale if r['index'] in ('flat','ivfpq')],[100,90,100,95,95])
        fig,ax=plt.subplots(figsize=(7,2.5))
        for name in ('flat','ivf','pq','ivfpq'):
            vals=[r for r in scale if r['index']==name]
            if vals: ax.plot([r['documents'] for r in vals],[r['p95_ms'] for r in vals],'o-',label=name)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Documents'); ax.set_ylabel('p95 index latency (ms)'); ax.legend(); fig.tight_layout(); chart=dest.parent/'scaling.png'; fig.savefig(chart,dpi=140); plt.close(fig)
        story.append(Image(str(chart),width=460,height=164))
        h('Compression and centroid sweeps')
        pq=[r for r in extended if r['study']=='compression' and r['index']=='pq']
        table(['m','ks','Recall@10','MiB'],[[r['m'],r['ks'],f(r['ann_recall@10']),f"{r['index_array_bytes']/2**20:.2f}"] for r in pq],[110,110,130,130])
        p('Complete nlist, nprobe, PQ and IVF-PQ grids are in ann_extended.csv. Scaling uses nested samples and exact top-k on each sample; the available eligible corpus caps the largest size. PQ stores one uint8 per subvector even for smaller codebooks.','SmallText')
    page()
    title('Error analysis and limitations')
    for case in test['errors']:
        h(case['query']['text'])
        p(f"Final nDCG@10 = {f(case['metrics']['final']['ndcg@10'])}; BM25 = {f(case['metrics']['bm25']['ndcg@10'])}.", 'SmallText')
        for row in case['top10']['final'][:1]:
            p(f"Top result: {row['title']} (grade {row['grade']}).", 'SmallText')
        for row in case['missed_relevant'][:1]:
            p(f"Missed relevant: {row['title']} (grade {row['grade']}); exact hybrid rank {row['ranks']['hybrid']}, ANN hybrid rank {row['ranks']['hybrid_ann']}, final rank {row['ranks']['final']}.", 'SmallText')
        for row in case['analysis']['rank_diagnostics'][:1]:
            p('Observed pattern: '+row['observed_pattern']+'.', 'SmallText')
    h('Limitations and next steps')
    p('LLM grades are proxy measurements and may favor some retrieval methods. Validate against independent human judgments, increase benchmark coverage, and examine full texts for ambiguous cases. Rank diagnostics describe observed behavior, not proof of semantic causes. Full results, model revisions and hashes are stored alongside this report.', 'SmallText')
    def footer(canvas, doc):
        canvas.setFont('Helvetica',8);canvas.drawString(57,30,'ResearchSearch | '+('SYNTHETIC TEST' if meta['fixture'] else 'Automated experimental report'));canvas.drawRightString(538,30,str(doc.page))
    SimpleDocTemplate(str(dest),pagesize=A4,leftMargin=57,rightMargin=57,topMargin=42,bottomMargin=45).build(story,onFirstPage=footer,onLaterPages=footer)
