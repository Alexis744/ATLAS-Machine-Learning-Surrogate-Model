main_folder="ATLAS-EXOT-2022-04_CalRatio+X_Reinterpretation"
mkdir -p "$main_folder"
mkdir -p "$main_folder/BDTs"
mkdir -p "$main_folder/Example_Samples"
curl -OJLH "Accept: application/x-tar" 
https://doi.org/10.17182/hepdata.153520.v1/r1
tar -xzvf reinterpretationMaterials.tar.gz
mv reinterpretationMaterials/*.csv "$main_folder/Example_Samples"
mv reinterpretationMaterials/*.py "$main_folder"
rm -f reinterpretationMaterials.tar.gz
rm -rf reinterpretationMaterials