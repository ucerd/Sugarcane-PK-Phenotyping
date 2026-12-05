function h=sha256_file(path)
fid=fopen(path,"rb");assert(fid>=0,"Cannot read file");
cleanup=onCleanup(@()fclose(fid));
md=java.security.MessageDigest.getInstance("SHA-256");
while ~feof(fid)
    b=fread(fid,1048576,"*uint8");md.update(typecast(b(:),"int8"));
end
h=lower(string(reshape(dec2hex(typecast(md.digest(),"uint8"),2).',1,[])));
end
