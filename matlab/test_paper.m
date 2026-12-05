function test_paper()
% Synthetic smoke test; no actual sugarcane images or network required.
rng(11);
[H,L,S]=paper_features(randi([0,255],[64 64 3],"uint8"));
assert(isequal([numel(H),numel(L),numel(S)],[1764,59,24]));
assert(abs(sum(L)-1)<1e-5);
[~,~,S0]=paper_features(zeros(64,64,3,"uint8"));assert(all(isfinite(S0)));
X=randn(50,40);[A,B,t]=fit_train_pca(X,randn(10,40),true,.95);
assert(isequal(size(A),[50 32])&&isequal(size(B),[10 32]));
assert(max(abs(t.mu-mean(X)))<1e-10);
[m,~]=paper_metrics(eye(5),["CP77-400","CPF-237","CPF-250","CPF-251","CPF-253"]);
assert(isequal(m,[100 1 1 1]));
root=string(tempname);mkdir(root);cleanup=onCleanup(@()rmdir(root,"s"));
classes=["CP77-400","CPF-237","CPF-250","CPF-251","CPF-253"];paths=strings(60,1);labels=paths;
for i=1:5
    for j=1:12
        k=(i-1)*12+j;paths(k)=sprintf("sample_%d_%d.png",i,j);labels(k)=classes(i);
        imwrite(randi([0,255],[64 64 3],"uint8"),fullfile(root,paths(k)));
    end
end
copyfile(fullfile(root,paths(1)),fullfile(root,"duplicate.png"));paths(end+1)="duplicate.png";labels(end+1)=classes(1);
copyfile(fullfile(root,paths(13)),fullfile(root,"conflict.png"));paths(end+1)="conflict.png";labels(end+1)=classes(3);
manifest=fullfile(root,"manifest.csv");writetable(table(paths,labels,VariableNames=["relative_path","variety"]),manifest);
out=fullfile(root,"out");result=run_paper(root,out,"validation",Manifest=manifest,Deep=false,Raw=true,Bootstrap=20);
assert(height(result)==12 && all(result.n_test==17));
T=readtable(fullfile(out,"split_manifest.csv"),TextType="string");assert(height(T)==59&&numel(unique(T.sha256))==59);
assert(all(T.split_HOG==T.split_ResNet50));
assert(isfile(fullfile(out,"results","lbp_knn","predictions.csv")));
mkdir(fullfile(root,"historical"));Q=prepare_manifest(root,manifest,fullfile(root,"historical"),"historical",42,false);
assert(height(Q)==62&&sum(Q.split=="test")==18);
disp("MATLAB synthetic smoke tests passed.");
end
