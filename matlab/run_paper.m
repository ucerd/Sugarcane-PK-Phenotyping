function results = run_paper(dataRoot,outDir,protocol,opts)
%RUN_PAPER Paper-aligned reconstruction or exact-hash-controlled validation.
% MATLAB R2023b+; Image Processing, Computer Vision, Statistics and Machine
% Learning, Deep Learning, ResNet-50 support package; Parallel Computing optional.
% Example: run_paper("/data/Sugarcane","outputs/matlab","validation")
arguments
    dataRoot (1,1) string
    outDir (1,1) string
    protocol (1,1) string {mustBeMember(protocol,["historical","validation"])} = "validation"
    opts.Manifest (1,1) string = ""
    opts.SharedSplit (1,1) string = ""
    opts.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 42
    opts.IndividualVariance (1,1) double = .95
    opts.Deep (1,1) logical = true
    opts.BatchSize (1,1) double {mustBePositive,mustBeInteger} = 32
    opts.Device (1,1) string {mustBeMember(opts.Device,["auto","cpu","gpu"])} = "auto"
    opts.Raw (1,1) logical = false
    opts.Bootstrap (1,1) double {mustBeInteger,mustBeNonnegative} = 10000
    opts.StrictPaper (1,1) logical = false
end
assert(opts.IndividualVariance>0 && opts.IndividualVariance<1,"PCA variance must be in (0,1)");
assert(~isfile(fullfile(outDir,"split_manifest.csv")) && ~isfolder(fullfile(outDir,"results")),"Use a fresh output directory");
if ~isfolder(outDir), mkdir(outDir); end
classes=["CP77-400","CPF-237","CPF-250","CPF-251","CPF-253"];
reps=["HOG","LBP","SFTA","HOG+LBP+SFTA","ResNet-50"];
cols=["split_HOG","split_LBP","split_SFTA","split_HOG_LBP_SFTA","split_ResNet50"];
if opts.Manifest=="", opts.Manifest=fullfile(dataRoot,"metadata","samples.csv"); end
if opts.SharedSplit~=""
    T=readtable(opts.SharedSplit,TextType="string",VariableNamingRule="preserve");
    assert(all(ismember(["relative_path","variety","sha256","protocol","split",cols],string(T.Properties.VariableNames))),"Invalid shared manifest");
    assert(all(T.protocol==protocol),"Shared protocol mismatch");
    assert(numel(unique(T.relative_path))==height(T),"Repeated paths");
    for i=1:height(T)
        assert(sha256_file(safe_path(dataRoot,T.relative_path(i)))==T.sha256(i),"Shared manifest SHA mismatch");
    end
    if protocol=="validation"
        assert(numel(unique(T.sha256))==height(T),"Duplicate in shared validation manifest");
    end
else
    T=prepare_manifest(dataRoot,opts.Manifest,outDir,protocol,opts.Seed,opts.StrictPaper);
end
assert(all(ismember(T.variety,classes)) && numel(unique(T.variety))==5,"Missing or invalid classes");
for i=1:5
    tr=T.(cols(i))=="development";te=T.(cols(i))=="test";
    assert(all(tr|te) && numel(unique(T.variety(tr)))==5 && numel(unique(T.variety(te)))==5,"Invalid partition");
    if protocol=="validation", assert(all(T.(cols(i))==T.split),"Non-common validation partition"); end
    overlap(i)=numel(intersect(T.sha256(tr),T.sha256(te))); %#ok<AGROW>
    if protocol=="validation", assert(overlap(i)==0,"Duplicate hash overlap"); end
    ntrain(i)=sum(tr);ntest(i)=sum(te); %#ok<AGROW>
end
writetable(T,fullfile(outDir,"split_manifest.csv"));
writetable(table(reps',ntrain',ntest',overlap',VariableNames=["representation","n_train","n_test","cross_partition_hashes"]),fullfile(outDir,"split_audit.csv"));
N=height(T); H=zeros(N,1764,"single"); L=zeros(N,59,"single"); S=zeros(N,24,"single");
paths=strings(N,1);
for i=1:N
    paths(i)=safe_path(dataRoot,T.relative_path(i));
    rgb=read_rgb(paths(i));
    [H(i,:),L(i,:),S(i,:)]=paper_features(preprocess_rgb(rgb,64,opts.Raw));
    if mod(i,250)==0, fprintf("Feature extraction %d/%d\n",i,N);end
end
F={H,L,S,[H,L,S]};
if opts.Deep
    net=resnet50; % ImageNet fixed network; no training
    D=zeros(N,2048,"single");
    for first=1:opts.BatchSize:N
        idx=first:min(N,first+opts.BatchSize-1);
        batch=zeros(224,224,3,numel(idx),"uint8");
        for j=1:numel(idx)
            batch(:,:,:,j)=preprocess_rgb(read_rgb(paths(idx(j))),224,opts.Raw);
        end
        D(idx,:)=single(activations(net,batch,"avg_pool",OutputAs="rows",MiniBatchSize=opts.BatchSize,ExecutionEnvironment=opts.Device));
    end
    F{5}=D;
end
save(fullfile(outDir,"features.mat"),"F","T","reps","-v7.3");
resultDir=fullfile(outDir,"results");mkdir(resultDir);
models=["SVM","KNN","LDA"]; rows=cell(0,16); viewRows=cell(0,6);
for r=1:numel(F)
    tr=T.(cols(r))=="development";te=T.(cols(r))=="test";
    X=double(F{r}); Y=categorical(T.variety,classes,classes);
    [ztrain,ztest,trans]=fit_train_pca(X(tr,:),X(te,:),r>=4,opts.IndividualVariance);
    assert(size(ztrain,1)>=5,"KNN needs five training images");
    for c=1:3
        rng(opts.Seed,"twister");
        switch models(c)
            case "SVM"
                learner=templateSVM(KernelFunction="linear",BoxConstraint=1,Standardize=false);
                model=fitcecoc(ztrain,Y(tr),Learners=learner,Coding="onevsall",ClassNames=categorical(classes,classes,classes));
            case "KNN"
                model=fitcknn(ztrain,Y(tr),NumNeighbors=5,Distance="cosine",Standardize=false,ClassNames=categorical(classes,classes,classes));
            case "LDA"
                % pseudoLinear handles rank-deficient covariance without test fitting.
                model=fitcdiscr(ztrain,Y(tr),DiscrimType="pseudoLinear",ClassNames=categorical(classes,classes,classes));
        end
        [pred,score]=predict(model,ztest);
        [~,order]=ismember(classes,string(model.ClassNames));score=score(:,order);
        C=confusionmat(Y(te),pred,Order=categorical(classes,classes,classes));
        [m,per]=paper_metrics(C,classes);
        ci=bootstrap_counts(C,opts.Bootstrap,opts.Seed);
        config=lower(replace(replace(reps(r),"+","_"),"-",""))+"_"+lower(models(c));
        dest=fullfile(resultDir,config);mkdir(dest);
        p=T(te,intersect(["sample_id","relative_path","variety","feature_type","sha256"],string(T.Properties.VariableNames),"stable"));
        p.prediction=string(pred);
        for k=1:5, p.("score_"+replace(classes(k),"-","_"))=score(:,k);end
        writetable(p,fullfile(dest,"predictions.csv"));
        writetable(per,fullfile(dest,"class_metrics.csv"));
        write_matrix(C,classes,fullfile(dest,"confusion_counts.csv"));
        write_matrix(100*C./sum(C,2),classes,fullfile(dest,"confusion_normalized_percent.csv"));
        plot_matrix(C,classes,fullfile(dest,"confusion.png"));
        write_roc(string(Y(te)),score,classes,dest);
        save(fullfile(dest,"pipeline.mat"),"model","trans","classes");
        rows(end+1,:)={protocol,reps(r),models(c),m(1),m(2),m(3),m(4),sum(tr),sum(te),size(X,2),size(ztrain,2),trans.varianceRetained,ci(1),ci(2),ci(3),ci(4)}; %#ok<AGROW>
        if ismember("feature_type",string(p.Properties.VariableNames))
            for v=unique(p.feature_type)'
                q=p.feature_type==v;viewRows(end+1,:)={reps(r),models(c),v,sum(q),numel(unique(p.variety(q))),100*mean(p.variety(q)==p.prediction(q))}; %#ok<AGROW>
            end
        end
    end
end
results=cell2table(rows,VariableNames=["protocol","representation","classifier","accuracy_percent","macro_precision","macro_recall","macro_f1","n_train","n_test","raw_dimensions","pca_components","pca_variance_retained","accuracy_ci_low","accuracy_ci_high","macro_f1_ci_low","macro_f1_ci_high"]);
writetable(results,fullfile(resultDir,"table5_all_results.csv"));
sorted=sortrows(results,["accuracy_percent","macro_f1"],"descend");[~,idx]=unique(sorted.representation,"stable");
writetable(sorted(idx,:),fullfile(resultDir,"table4_descriptive_test_best.csv"));
if ~isempty(viewRows),writetable(cell2table(viewRows,VariableNames=["representation","classifier","feature_type","n","n_true_classes","accuracy_percent"]),fullfile(resultDir,"view_metrics.csv"));end
meta=struct("protocol",protocol,"seed",opts.Seed,"cv_folds",0,"individual_pca_variance",opts.IndividualVariance,"combined_deep_pca",32,"bootstrap_repetitions",opts.Bootstrap,"matlab_version",version,"toolboxes",ver,"raw",opts.Raw,"deep",opts.Deep,"device",opts.Device,"historical_exact_reproduction",false,"group_disjoint",false);
fid=fopen(fullfile(resultDir,"run_metadata.json"),"w");fprintf(fid,"%s\n",jsonencode(meta,PrettyPrint=true));fclose(fid);
disp(results);
end

function rgb=read_rgb(path)
[rgb,map]=imread(path);
if ~isempty(map),rgb=im2uint8(ind2rgb(rgb,map));else,rgb=im2uint8(rgb);end
if size(rgb,3)==1,rgb=repmat(rgb,1,1,3);end
rgb=rgb(:,:,1:3);
end
function write_matrix(C,classes,path)
t=array2table(C,VariableNames=cellstr(classes));t=addvars(t,classes',Before=1,NewVariableNames="actual");writetable(t,path);
end
function plot_matrix(C,classes,path)
f=figure(Visible="off",Position=[100,100,1050,450]);
tiledlayout(1,2);nexttile;imagesc(C);colorbar;title("Counts");axis square
xticks(1:5);yticks(1:5);xticklabels(classes);yticklabels(classes);xtickangle(45);xlabel("Predicted");ylabel("Actual");
for i=1:5,for j=1:5,text(j,i,string(C(i,j)),HorizontalAlignment="center",Color="k");end,end
nexttile;P=100*C./sum(C,2);imagesc(P,[0 100]);colorbar;title("Row-normalized (%)");axis square
xticks(1:5);yticks(1:5);xticklabels(classes);yticklabels(classes);xtickangle(45);xlabel("Predicted");ylabel("Actual");
for i=1:5,for j=1:5,text(j,i,sprintf("%.1f",P(i,j)),HorizontalAlignment="center",Color="k");end,end
exportgraphics(f,path,Resolution=200);close(f);
end

function write_roc(y,score,classes,dest)
f=figure(Visible="off");hold on;areas=zeros(5,1);
for k=1:5
    [x,z,~,areas(k)]=perfcurve(cellstr(y),score(:,k),char(classes(k)));
    plot(x,z,DisplayName=classes(k));
end
plot([0 1],[0 1],"k--",HandleVisibility="off");legend(Location="southeast");
xlabel("False positive rate");ylabel("True positive rate");title("One-vs-rest ROC");
exportgraphics(f,fullfile(dest,"roc.png"),Resolution=200);close(f);
writetable(table([classes';"macro"],[areas;mean(areas)],VariableNames=["class","auc"]),fullfile(dest,"roc_auc.csv"));
end
