set -eu
mkdir -p tmp/rfam
python3 -B data.py
cd tmp/rfam
if [ ! -f Rfam.cm.i1i ];then gzip -dc "$CM" >Rfam.cm; "$RB/cmpress" Rfam.cm;fi
"$RB/cmscan" --cpu 1 --noali --rfam --cut_ga --toponly --tblout val.tbl Rfam.cm val.fa >../../logs/scan.log
for f in $(awk '!/^#/{print $2}' val.tbl|sort -u);do
 "$RB/cmfetch" Rfam.cm "$f" > "$f.cm"
 "$RB/cmsearch" --cpu 1 --noali --cut_ga --toponly --tblout "$f.tbl" "$f.cm" train.fa >"$f.log"
 echo "$f" "$(grep -vc '^#' "$f.tbl")"
done
