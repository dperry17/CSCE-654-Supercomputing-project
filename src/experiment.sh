matrices=(../data/G31/G31.mtx ../data/ca2010/ca2010.mtx ../data/pdb1HYS/pdb1HYS.mtx ../data/webbase-1M/webbase-1M.mtx)
versions=(triton cusparse cuda)

for v in "${versions[@]}"; do
  for m in "${matrices[@]}"; do
      python3 main.py -A "$m" -v "$v"
  done
done
