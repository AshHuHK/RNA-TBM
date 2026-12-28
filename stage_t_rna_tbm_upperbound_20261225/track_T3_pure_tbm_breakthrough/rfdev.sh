set -eu
cd rfdev
if [ ! -s Rfam.cm.i1i ];then gzip -dc "$CM" >Rfam.cm; "$RB/cmpress" Rfam.cm;fi
"$RB/cmscan" --cpu 1 --noali --rfam --cut_ga --toponly --tblout dev.tbl Rfam.cm dev.fa >dev.log
for f in $(awk '!/^#/{print $2}' dev.tbl|sort -u);do
 "$RB/cmfetch" Rfam.cm "$f" > "$f.cm"
 "$RB/cmsearch" --cpu 1 --noali --cut_ga --toponly --tblout "$f.tbl" "$f.cm" train.fa >"$f.log"
 echo "$f" "$(grep -vc '^#' "$f.tbl")"
done
cd ..
python3 -Bu rfdev_pp.py
