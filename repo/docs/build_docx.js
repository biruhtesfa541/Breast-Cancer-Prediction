const fs=require('fs');const D=require('/opt/npm-tools/node_modules/docx');
const {Document,Packer,Paragraph,TextRun,ImageRun,Table,TableRow,TableCell,WidthType,ShadingType,AlignmentType,HeadingLevel,Footer,PageNumber,BorderStyle,LevelFormat,TabStopType,LeaderType,PageBreak}=D;
const data=JSON.parse(fs.readFileSync('docdata.json'));const FIGDIR='../reports/figures/';
const pages=fs.existsSync('pages.json')?JSON.parse(fs.readFileSync('pages.json')):{};
const W=9072, FONT='Arial';
// ---- inline markup: **bold**, *italic* ----
function runs(s,o={}){const out=[];const re=/(\*\*[^*]+\*\*|\*[^*]+\*)/g;let last=0,m;
 while((m=re.exec(s))){if(m.index>last)out.push(new TextRun({text:s.slice(last,m.index),font:FONT,...o}));
  const t=m[0];if(t.startsWith('**'))out.push(new TextRun({text:t.slice(2,-2),bold:true,font:FONT,...o}));else out.push(new TextRun({text:t.slice(1,-1),italics:true,font:FONT,...o}));last=m.index+t.length;}
 if(last<s.length)out.push(new TextRun({text:s.slice(last),font:FONT,...o}));return out;}
const body=(s,o={})=>new Paragraph({children:runs(s),spacing:{line:360,after:100},alignment:AlignmentType.LEFT,...o});
const H1=t=>new Paragraph({heading:HeadingLevel.HEADING_1,children:[new TextRun({text:t,font:FONT})]});
const H2=t=>new Paragraph({heading:HeadingLevel.HEADING_2,children:[new TextRun({text:t,font:FONT})]});
const bullets=(arr)=>arr.map(s=>new Paragraph({numbering:{reference:'bl',level:0},children:runs(s),spacing:{line:360,after:40}}));
let figN=0,tabN=0;const toc=[],lof=[],lot=[];
function fig(file,width,caption,label){const [w,h]=data.sizes[file];const lab=label||('Figure '+(++figN));lof.push([lab,caption]);
 return [new Paragraph({children:[new ImageRun({type:'png',data:fs.readFileSync(FIGDIR+file),transformation:{width,height:Math.round(width*h/w)},altText:{title:lab,description:caption,name:file}})],alignment:AlignmentType.CENTER,spacing:{before:120,after:40},keepNext:true}),
  new Paragraph({children:[new TextRun({text:lab+': ',bold:true,font:FONT,size:19}),...runs(caption,{size:19})],alignment:AlignmentType.CENTER,spacing:{line:240,after:200}})];}
function cell(t,w,o={}){return new TableCell({width:{size:w,type:WidthType.DXA},margins:{top:50,bottom:50,left:80,right:80},shading:o.head?{type:ShadingType.CLEAR,fill:'E8EDF2',color:'auto'}:(o.fill?{type:ShadingType.CLEAR,fill:o.fill,color:'auto'}:undefined),
 children:[new Paragraph({children:runs(String(t),{size:18,bold:!!o.head}),alignment:o.right?AlignmentType.RIGHT:AlignmentType.LEFT,spacing:{line:240}})]});}
function table(caption,cols,head,rows,opt={}){const lab='Table '+(opt.label||(++tabN));lot.push([lab,caption]);const bd={style:BorderStyle.SINGLE,size:4,color:'B8C2CC'};
 const tb=new Table({width:{size:W,type:WidthType.DXA},columnWidths:cols,borders:{top:bd,bottom:bd,left:bd,right:bd,insideHorizontal:bd,insideVertical:bd},
  rows:[new TableRow({tableHeader:true,cantSplit:true,children:head.map((h,i)=>cell(h,cols[i],{head:true,right:opt.right&&opt.right.includes(i)}))}),...rows.map(r=>new TableRow({cantSplit:true,children:r.map((c,i)=>cell(c,cols[i],{right:opt.right&&opt.right.includes(i)}))}))]});
 return [new Paragraph({children:[new TextRun({text:lab+': ',bold:true,font:FONT,size:19}),...runs(caption,{size:19})],spacing:{before:160,after:80,line:240},keepNext:true}),tb,new Paragraph({children:[],spacing:{after:120}})];}
const mono=(lines)=>lines.map(l=>new Paragraph({children:[new TextRun({text:l,font:'Courier New',size:17})],spacing:{line:240},keepNext:true,keepLines:true,shading:{type:ShadingType.CLEAR,fill:'F2F5F8',color:'auto'}}));
const f=(v,d=3)=>Number(v).toFixed(d);

// ================= CONTENT =================
const C=[];const headings=[];
const h1=t=>{headings.push([1,t]);C.push(H1(t));};const h2=t=>{headings.push([2,t]);C.push(H2(t));};
h1('1 Introduction');
h2('1.1 Context and problem');
C.push(body('Breast cancer is the most commonly diagnosed cancer worldwide, with about 2.3 million new cases in 2020 (Sung et al., 2021), and diagnosing it early markedly improves the chance of successful treatment. A fine-needle aspirate (FNA) of a breast mass is a minimally invasive step in this process: cells are imaged and the cell nuclei are assessed. A group of oncologists saw an AI model classify tumours impressively at a trade fair, but nobody could explain why it called one tumour malignant and another benign, and the validity of some predictions was questioned. The problem is therefore trust, not accuracy alone: clinicians rely on a tool only if they can check its reasoning against their own knowledge (Rudin, 2019).'));
h2('1.2 Data science use case');
C.push(body('The task is a supervised binary classification on tabular data: predict from 30 nucleus measurements per FNA image whether a tumour is malignant (positive class) or benign. Four success criteria follow from the brief: (1) an F1 score above 0.95 on unseen patients; (2) interpretability, meaning that each prediction can be traced to named measurements with a direction and a size; (3) an error analysis showing where and why the model fails; (4) a proposal for use in daily work. The costs of errors are asymmetric. A missed malignancy (false negative) is more serious than a false alarm (false positive), which leads to further examination. Recall is therefore reported next to F1 and the decision threshold is made adjustable. Where the two compete, interpretability decides, as it is the stated final aim.'));
h2('1.3 Approach and repository structure');
C.push(body('The project follows CRISP-DM (Chapman et al., 2000). Its phases map directly onto the chapters of this report (Table 1). The Git repository mirrors this logic. Raw data are read-only, every step is a numbered script with a fixed random seed (42), and large artefacts such as trained models are kept out of version control.'));
C.push(...table('CRISP-DM phases, their content in this study and their place in the repository',[1900,3000,900,3272],['Phase','Content','Chapter','Repository location'],[
 ['Business understanding','Trust problem, success criteria','1','docs/'],
 ['Data understanding','Quality assessment, exploratory analysis','2','src/01_clean_eda.py, reports/'],
 ['Data preparation','Cleaning, split, pipeline','3','src/01_clean_eda.py, data/processed/'],
 ['Modelling','Seven candidates, nested cross-validation','4, 5','src/02_train_evaluate.py, models/'],
 ['Evaluation','Test set, error analysis','5, 6','src/03_final_model.py, reports/'],
 ['Deployment','Dashboard, monitoring','7','dashboard/, tests/ (proposed)']]));
C.push(...mono(['breast-cancer-xai/','|-- README.md, requirements.txt, .gitignore','|-- data/            raw/ (read-only)   processed/ (clean, train, test)','|-- notebooks/       exploration only','|-- src/             common.py  01_clean_eda.py  02_train_evaluate.py  03_final_model.py','|-- models/          final_model.joblib   (not committed; rebuilt by the scripts)','|-- reports/         figures/  tables/  case_study.docx','|-- dashboard/       dashboard.html  dashboard_data.json','|-- tests/           data-schema, range and regression tests (proposed)','`-- docs/            CRISP-DM notes, decision log']));
C.push(new Paragraph({children:[],spacing:{after:120}}));

h1('2 Data understanding and quality');
h2('2.1 Dataset and quality assessment');
C.push(body('The Wisconsin Diagnostic Breast Cancer data (Street et al., 1993; Bennett & Mangasarian, 1992) contain 569 patients: 357 benign (62.7 %) and 212 malignant (37.3 %). Ten nucleus characteristics (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) are summarised per image as mean, standard error (SE) and worst value, giving 30 features. Table 2 lists the quality checks and the decision taken for each.'));
C.push(...table('Data quality assessment and resulting actions',[1750,4150,3172],['Check','Result','Action'],[
 ['Completeness','No missing values; one empty trailing column caused by a trailing comma in the header','Empty column dropped'],
 ['Duplicates','No duplicate rows or IDs','ID removed (identifier, no predictive meaning)'],
 ['Types, plausibility','All features numeric, none negative; radius and area consistent (r = 0.987)','None needed'],
 ['Zero values','78 zeros, all in the concavity and concave-points columns (13 patients, 6 columns)','Kept: zero means a convex contour'],
 ['Outliers (1.5 x IQR)','608 of 17,070 values (3.6 %); 171 patients (30 %) have at least one; two thirds of them are malignant','Kept: extremes carry clinical signal'],
 ['Skewness','22 of 30 features have |skew| > 1 (mainly SE and area)','Not transformed, to keep coefficients readable'],
 ['Class balance','37 % malignant, mildly imbalanced','Stratified splits, no resampling'],
 ['Collinearity','21 feature pairs with |r| > 0.90 (radius and perimeter: 0.998)','Correlation filter in the pipeline']]));
h2('2.2 Findings for the business partners');
C.push(body('Figure 1 shows the two messages that matter most. First, the classes are separable: 26 of 30 features differ between benign and malignant tumours at p < 0.001 (Mann-Whitney test). The largest standardised differences (Cohen\'s d) belong to concave points (worst) with d = 2.60, perimeter (worst) with 2.37, concave points (mean) with 2.33 and radius (worst) with 2.32. In plain terms, malignant nuclei are larger (median worst radius 20.6 versus 13.4) and have a more irregular contour (median worst concave points 0.182 versus 0.074). Second, many features are near-duplicates. Radius, perimeter and area measure the same thing, so one fact is counted three times. This matters later, when importance is attributed to individual features (Appendix, Figure A1).'));
C.push(...fig('fig01_balance_effect.png',540,'Class balance (left) and the ten features that separate the classes most (right)'));
h2('2.3 Critical assessment');
C.push(body('The data are complete and consistent, so no imputation was needed. Limits remain. The data come from one source and 569 patients, the features are pre-computed from images that we cannot inspect, and no clinical or demographic variables are available. This benchmark is known to be easy, so high accuracy is expected and the real value of this study lies in interpretability and honest error analysis.'));

h1('3 Data preparation');
C.push(body('Cleaning followed Table 2: the empty column and the ID were dropped and the diagnosis was encoded as 1 (malignant) and 0 (benign). A stratified 80/20 split with seed 42 produced 455 training patients (170 malignant) and 114 test patients (42 malignant). The test set stayed untouched until the final model was chosen. All further steps run inside one scikit-learn pipeline (Pedregosa et al., 2011), so they are learned on training folds only and cannot leak information:'));
C.push(...bullets(['**Correlation filter** (|r| > 0.90): of each correlated pair the first column in file order is kept. This removes 9 of 30 features (perimeter and area columns, radius worst, texture worst, concave points mean) and leaves 21. Radius mean therefore stands in for the whole size block.','**Standardisation** (z-scores): required for regularised logistic regression and it makes coefficients comparable across features with different units.']));
C.push(body('Four common steps were deliberately not applied. Outliers were kept (Table 2). Resampling methods were skipped because 37 % minority share is mild. Log transforms were skipped to keep effects interpretable. Principal component analysis was rejected because components cannot be named in clinical terms. Feature selection therefore combines the filter with the regularisation inside the models (Section 4).'));

h1('4 Modelling');
h2('4.1 Candidate models');
C.push(body('Seven candidates were built with increasing complexity: logistic regression with L2 penalty (ridge; Hoerl & Kennard, 1970) on all 30 features, logistic regression with L1 penalty (lasso; Tibshirani, 1996), logistic regression with L2 penalty on the 21 filtered features, a decision tree (Breiman et al., 1984), a random forest (Breiman, 2001), gradient boosting (Friedman, 2001) and a support vector machine with RBF kernel (Cortes & Vapnik, 1995) as a black-box reference. Overfitting was controlled in three ways: regularisation strength, tree depth and leaf size were tuned by 5-fold grid search on F1; performance was estimated by nested cross-validation (5 folds, 3 repeats), whose outer folds never see the tuning (Varma & Simon, 2006); and a learning curve was inspected (Appendix, Figure A4).'));
h2('4.2 Results and model choice');
C.push(...fig('fig06_model_comparison.png',470,'Nested cross-validated F1 (mean and standard deviation) and hold-out test F1 of all candidates'));
C.push(body('Figure 2 shows that the three logistic variants and the SVM form a leading group with cross-validated F1 between 0.955 and 0.962 (standard deviation 0.014 to 0.022). Random forest (0.937), gradient boosting (0.944) and the decision tree (0.897) are lower. The differences inside the leading group are smaller than the fold-to-fold variation, so accuracy cannot rank them and the choice rests on interpretability and stability. **Logistic regression with L2 penalty on the 21 filtered features (C = 0.3)** was selected: cross-validated F1 0.961 +/- 0.014 (the smallest spread), precision 0.982, and a test F1 of 0.976. The decision tree is the most readable model but misses the 0.95 target. The model computes log-odds = -0.75 + sum of (beta_j x z_j), where z_j is the standardised measurement, and converts them to a probability with the logistic function.'));

h1('5 Interpretability');
h2('5.1 What the model relies on');
C.push(body('Each coefficient is the change in log-odds of malignancy per one standard deviation of a measurement, other features held constant; exp(beta) is the odds ratio. Figure 3 shows the coefficients with 95 % bootstrap intervals (300 resamples). The largest are radius mean (+1.52, odds ratio 4.6), radius SE (+1.37, 3.9), texture mean (+1.00, 2.7), concave points worst (+0.99, 2.7), concavity mean (+0.87, 2.4) and symmetry worst (+0.82, 2.3). The eleven largest coefficients keep their sign in 100 % of the resamples. Nine small ones have intervals that include zero, so they add no reliable information and are candidates for removal. Two negative coefficients (fractal dimension mean, compactness SE) should not be read as "more of this means benign". With correlated predictors a coefficient acts as a correction to the others, not as a biological statement.'));
C.push(...fig('fig07_coefficients.png',400,'Standardised coefficients of the final model with 95 % bootstrap intervals'));
h2('5.2 Agreement across models');
C.push(body('Permutation importance on the test set (Figure 4) shows that the models agree on the families of features but not on the individual member. Concave points (worst) is among the top five in all three models. Random forest and gradient boosting rely on size features (worst area, perimeter, radius), which the correlation filter removed for the logistic model, where radius mean takes this role. The rank correlation between logistic coefficients (30 features) and forest importances is only 0.46. For the oncologists we therefore present importance by group: **size**, **contour irregularity** (concavity and concave points), **texture** and **symmetry**. This is stable across models, whereas single-feature rankings are not.'));
C.push(...fig('fig08_perm_importance.png',540,'Permutation importance (drop in AUC when a feature is shuffled) on the hold-out set for three models'));
h2('5.3 Explaining a single patient');
C.push(body('The model is additive, so the explanation of one prediction is exact, not an approximation: the intercept plus the contributions beta_j x z_j equals the log-odds. The dashboard (Section 7) draws these contributions. For example, patient 862548 is malignant in the record but receives only 46.4 %: concave points worst (+0.61) pushes towards malignant, while radius SE (-0.57) and symmetry worst (-0.25) push back. For non-experts the model can be described as a scorecard in which every measurement adds or subtracts points.'));

h1('6 Evaluation and error analysis');
h2('6.1 Performance');
C.push(body('On the 114 unseen patients the model reaches an F1 of 0.976 and so meets the target (Table 3). Because only 42 patients are malignant, the 95 % bootstrap interval is wide (F1 0.933 to 1.000, recall 0.875 to 1.000). Cross-validated predictions for all 569 patients give a steadier estimate: F1 0.969, recall 0.962, 13 errors in total (2.3 %). Training F1 is 0.982, test F1 0.976 and cross-validated F1 0.961. The learning curve (Appendix, Figure A4) shows a gap of about 0.02 that narrows with more data, so overfitting is mild and more patients would help.'));
C.push(...table('Performance of the final model',[3000,3036,3036],['Metric','Hold-out test (n = 114)','Cross-validated (n = 569)'],[
 ['F1','0.976 (0.933 to 1.000)','0.969'],['Recall','0.952 (0.875 to 1.000)','0.962'],['Precision','1.000','0.976'],['AUC','0.996','0.994'],['Accuracy','0.982','0.977'],['Errors','2 missed, 0 false alarms','8 missed, 5 false alarms']],{right:[1,2]}));
C.push(...fig('fig09_confusion_roc.png',430,'Confusion matrix on the hold-out set and ROC curves'));
h2('6.2 Where the model fails');
C.push(body('Figure 6 and the error profile explain the 13 cross-validated errors. The 8 **missed malignancies** have probabilities between 0.01 and 0.48 (median 0.13). They are tumours of average size (mean radius +0.02 standard deviations versus +0.98 for correctly found cases) with low symmetry values: small, regular-looking cancers that resemble benign ones. The 5 **false alarms** all lie just above the threshold (0.52 to 0.61). They are benign tumours with irregular contours (concavity SE +1.79, concavity worst +1.30 standard deviations above average). The errors are thus plausible: the model fails where morphology misleads, as a human reader might.'));
C.push(...fig('fig10_errors_threshold.png',540,'Cross-validated probabilities with misclassified patients circled (left) and the threshold trade-off (right)'));
C.push(body('Two weaknesses matter in practice. First, probability is no safety net: only 7 of the 13 errors fall into the uncertain band of 20 to 80 % (56 patients), and 6 misses lie below 20 %. A benign prediction must never replace pathology. Second, the threshold trades one error for another. Lowering it from 0.5 to 0.3 cuts the misses from 8 to 6 but raises false alarms from 5 to 14; going to 0.1 leaves 2 misses at the price of 57 false alarms (precision 0.79). We suggest 0.5 as default and 0.3 as a high-sensitivity mode, chosen by the clinician. Calibration is good at the extremes but not perfect: predicted 0.17 corresponds to an observed 0.07 (Appendix, Figure A4).'));

h1('7 Integration into daily work');
h2('7.1 Dashboard');
C.push(body('The interactive dashboard (Figure 7) turns the model into a second opinion beside the cytologist\'s own reading. It shows (i) a patient list sorted by risk with filters for flagged, uncertain and misclassified cases, (ii) for the selected patient the risk on a bar with the threshold and the uncertain zone marked, (iii) the largest contributions, (iv) what-if sliders that recompute the real model, and (v) a threshold explorer with the live confusion matrix. A model view shows the coefficients and the comparison table. In use, the digitised FNA features enter the model, the risk and explanation appear next to the clinician\'s assessment, and a disagreement or a close call triggers a review. The page is labelled a research prototype.'));
C.push(...fig('fig12_dashboard.png',470,'Dashboard: patient list, risk, drivers of the prediction and what-if sliders (hold-out patients)'));
h2('7.2 Operation and further development');
C.push(body('New data should enter through a continuous-integration routine: schema and range checks against the training distribution, an automated retraining script, and a comparison with the current model on the frozen test set plus new, pathology-confirmed cases. A new version is released only if F1 and recall do not get worse. In operation the share of cases flagged as malignant, feature drift and agreement with pathology are monitored, and every prediction is logged with the model version. Before clinical use, external and prospective validation on other sites, a usability study with oncologists and regulatory clearance as medical-device software would be required; these were out of scope here.'));

h1('8 Conclusion');
C.push(body('The study translated the oncologists\' trust problem into an interpretable classification task and met the target: a regularised logistic regression on 21 uncorrelated features reaches F1 0.976 on 114 unseen patients and 0.969 in cross-validation, equal to the best black-box candidate within the statistical noise. Its decisions can be read directly: size and contour irregularity drive malignancy risk, consistently across models, and every single prediction decomposes exactly into feature contributions. The error analysis shows the limits honestly: 2.3 % of patients are misclassified, small regular-looking malignancies are the typical miss, and the probability cannot warn about all of them. Further limits are the single data source, a small test set and the pre-computed features. Next steps are external validation, removal of the nine unreliable features, calibration checks and the usability study with the oncologists who raised the question.'));

// ---------- appendices & back matter ----------
const FRONT=[],BACK=[],tocHeads=[];
const H1np=(t)=>new Paragraph({heading:HeadingLevel.HEADING_1,spacing:{before:500,after:140},children:[new TextRun({text:t,font:FONT})]});
const H1pb=(t)=>new Paragraph({heading:HeadingLevel.HEADING_1,pageBreakBefore:true,children:[new TextRun({text:t,font:FONT})]});
const refs=[
 'Bennett, K. P., & Mangasarian, O. L. (1992). Robust linear programming discrimination of two linearly inseparable sets. *Optimization Methods and Software, 1*(1), 23-34.',
 'Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.',
 'Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and regression trees*. Wadsworth.',
 'Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.',
 'Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273-297.',
 'Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189-1232.',
 'Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55-67.',
 'Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.',
 'Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence, 1*(5), 206-215.',
 'Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. In *Proceedings of SPIE 1905: Biomedical Image Processing and Biomedical Visualization* (pp. 861-870). SPIE.',
 'Sung, H., Ferlay, J., Siegel, R. L., Laversanne, M., Soerjomataram, I., Jemal, A., & Bray, F. (2021). Global cancer statistics 2020: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. *CA: A Cancer Journal for Clinicians, 71*(3), 209-249.',
 'Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B, 58*(1), 267-288.',
 'Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, Article 91.'];
const abbr=[['AUC','Area under the ROC curve'],['CI','Continuous integration (Section 7.2) / confidence interval (Section 6.1)'],['CRISP-DM','Cross-Industry Standard Process for Data Mining'],['CV','Cross-validation'],['FNA','Fine-needle aspirate'],['GUI','Graphical user interface'],['IQR','Interquartile range'],['L1 / L2','Lasso / ridge penalty'],['ROC','Receiver operating characteristic'],['SD','Standard deviation'],['SE','Standard error'],['SVM','Support vector machine']];
// appendices
const APP=[];
const A1=(t)=>{tocHeads.push([1,t]);APP.push(H1pb(t));};
A1('Appendix A: Additional exploratory and diagnostic figures');
APP.push(...fig('fig03_corr_heatmap.png',400,'Correlation of the ten mean features with each other and with the diagnosis','Figure A1'));
APP.push(...fig('fig02_distributions.png',500,'Distributions of six key features by diagnosis','Figure A2'));
APP.push(...fig('fig04_outliers_skew.png',500,'Features with the most IQR outliers (left) and the highest skewness (right)','Figure A3'));
APP.push(...fig('fig11_learning_calibration.png',500,'Learning curve (training and 5-fold validation F1) and cross-validated calibration','Figure A4'));
A1('Appendix B: Model comparison in detail');
const clean=s=>s.replace(/clf__/g,'').replace(/[{}']/g,'');
APP.push(...table('Nested cross-validation (mean +/- SD), test results and selected hyperparameters of all candidates',[1700,1400,1050,1050,1050,2822],['Model','CV F1','Test F1','Test recall','Test precision','Selected hyperparameters'],
 data.comp.map(r=>[r.model,f(r.cv_f1)+' +/- '+f(r.cv_f1_sd),f(r.test_f1),f(r.test_recall),f(r.test_precision),clean(r.best_params)]),{label:'B1'}));
A1('Appendix C: Misclassified patients');
APP.push(...table('The 13 patients misclassified in cross-validation at threshold 0.5',[2000,2200,2600,2272],['Patient ID','Recorded diagnosis','Predicted probability of malignancy','Error type'],
 data.mis.map(r=>[r.id,r.diagnosis==='M'?'Malignant':'Benign',f(r.oof_p,2),r.err==='FN'?'Missed malignancy':'False alarm']),{label:'C1',right:[2]}));
A1('Appendix D: Reproducibility');
APP.push(body('Run the three scripts in src/ in numbered order from the repository root with Python 3.13 and scikit-learn 1.9; the random seed is fixed to 42. Script 01 cleans the data and produces the exploratory figures, script 02 runs the nested cross-validation of all candidates, and script 03 fits the final analysis, error tables and the dashboard data. The dashboard (dashboard/dashboard.html) is a single self-contained file.',{spacing:{line:300,after:100}}));

// back matter
tocHeads.push([1,'References']);BACK.push(H1pb('References'));
refs.forEach(r=>BACK.push(new Paragraph({children:runs(r),spacing:{line:276,after:100},indent:{left:567,hanging:567}})));
tocHeads.push([1,'List of appendices']);BACK.push(H1np('List of appendices'));
['Appendix A: Additional exploratory and diagnostic figures','Appendix B: Model comparison in detail','Appendix C: Misclassified patients','Appendix D: Reproducibility'].forEach(a=>BACK.push(new Paragraph({children:runs(a),spacing:{line:276,after:80}})));

// front matter
const tocLine=(lvl,text,key)=>new Paragraph({tabStops:[{type:TabStopType.RIGHT,position:W,leader:LeaderType.DOT}],indent:{left:lvl===2?400:0},spacing:{line:276,after:60},children:[new TextRun({text:text+'\t'+(pages[key]||'0'),font:FONT,bold:lvl===1})]});
const title=[];const sp=n=>new Paragraph({children:[],spacing:{before:n}});
title.push(sp(1200),new Paragraph({children:[new TextRun({text:'IU International University of Applied Sciences',font:FONT,size:24,color:'555555'})],alignment:AlignmentType.CENTER}),
 new Paragraph({children:[new TextRun({text:'Bachelor of Data Science',font:FONT,size:22,color:'555555'})],alignment:AlignmentType.CENTER,spacing:{before:60}}),sp(1400),
 new Paragraph({children:[new TextRun({text:'Case Study',font:FONT,size:26,color:'555555'})],alignment:AlignmentType.CENTER}),
 new Paragraph({children:[new TextRun({text:'Development of an Interpretable Model for Breast Cancer Prediction',font:FONT,size:44,bold:true})],alignment:AlignmentType.CENTER,spacing:{before:200,after:200,line:560}}),
 new Paragraph({children:[new TextRun({text:'Task 1 - Course: Model Engineering (DLBDSME01)',font:FONT,size:24})],alignment:AlignmentType.CENTER}),sp(1800));
[['Student','Biruh [surname]'],['Matriculation number','[to be completed]'],['Tutor','[to be completed]'],['Date of submission','24 December 2026']].forEach(([a,b])=>title.push(new Paragraph({tabStops:[{type:TabStopType.LEFT,position:3400}],indent:{left:1700},spacing:{after:100},children:[new TextRun({text:a+':\t',font:FONT,bold:true,size:22}),new TextRun({text:b,font:FONT,size:22})]})));
const tocSec=[new Paragraph({children:[new TextRun({text:'Table of contents',font:FONT,bold:true,size:30})],spacing:{after:200}})];
const frontHeads=[[1,'List of figures and tables'],[1,'List of abbreviations']];
const allToc=[...frontHeads,...headings,...tocHeads];
allToc.forEach(([l,t])=>tocSec.push(tocLine(l,t,t)));
const lofSec=[H1pb('List of figures and tables'),new Paragraph({children:[new TextRun({text:'Figures',bold:true,font:FONT})],spacing:{before:120,after:80}})];
lof.forEach(([l,c])=>lofSec.push(tocLine(0,l+': '+c,l)));
lofSec.push(new Paragraph({children:[new TextRun({text:'Tables',bold:true,font:FONT})],spacing:{before:200,after:80}}));
lot.forEach(([l,c])=>lofSec.push(tocLine(0,l+': '+c,l)));
const abSec=[H1pb('List of abbreviations')];
abbr.forEach(([a,b])=>abSec.push(new Paragraph({tabStops:[{type:TabStopType.LEFT,position:1700}],indent:{left:1700,hanging:1700},spacing:{line:276,after:60},children:[new TextRun({text:a+'\t',bold:true,font:FONT}),new TextRun({text:b,font:FONT})]})));
// first body H1 should start on new page: replace first H1 with page-break version
C[0]=H1pb('1 Introduction');
const footer=new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:[PageNumber.CURRENT],font:FONT,size:20})]})]});
const doc=new Document({creator:'Biruh',title:'Development of an Interpretable Model for Breast Cancer Prediction',
 styles:{default:{document:{run:{font:FONT,size:22}}},paragraphStyles:[
  {id:'Heading1',name:'Heading 1',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:FONT,size:28,bold:true},paragraph:{spacing:{before:300,after:140},keepNext:true,outlineLevel:0}},
  {id:'Heading2',name:'Heading 2',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:FONT,size:24,bold:true},paragraph:{spacing:{before:200,after:100},keepNext:true,outlineLevel:1}}]},
 numbering:{config:[{reference:'bl',levels:[{level:0,format:LevelFormat.BULLET,text:'\u2022',alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:567,hanging:283}}}}]}]},
 sections:[{properties:{titlePage:true,page:{size:{width:11906,height:16838},margin:{top:1417,bottom:1417,left:1417,right:1417}}},
  footers:{default:footer,first:new Footer({children:[new Paragraph({children:[]})]})},
  children:[...title,new Paragraph({children:[new PageBreak()]}),...tocSec,...lofSec,...abSec,...C,...BACK,...APP]}]});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync('case_study.docx',b);
 fs.writeFileSync('keys.json',JSON.stringify({heads:allToc.map(x=>x[1]),figs:lof.map(x=>x[0]),tabs:lot.map(x=>x[0])}));console.log('written');});
