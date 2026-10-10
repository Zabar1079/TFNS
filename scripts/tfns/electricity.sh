python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "Electricity.csv" --strategy-args '{"horizon":96}' --model-name 'tfns.TFNS' --model-hyper-params '{"batch_size":4,"d_model":32,"lr":0.005,"horizon":96,"seq_len":512,"dropout":0.0,"k":2,"patience":5,"patch_len":16,"stride":8,"heads":4,"tfi_layers":4,"loss":"MAE"}' --gpus 0 --num-workers 1 --timeout 60000 --save-path "TFNS/Electricity" 

python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "Electricity.csv" --strategy-args '{"horizon":192}' --model-name 'tfns.TFNS' --model-hyper-params '{"batch_size":4,"d_model":32,"lr":0.0005,"horizon":192,"seq_len":512,"dropout":0.1,"k":1,"patience":5,"patch_len":32,"stride":8,"heads":2,"tfi_layers":1,"loss":"MAE"}' --gpus 0 --num-workers 1 --timeout 60000 --save-path "TFNS/Electricity" 

python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "Electricity.csv" --strategy-args '{"horizon":336}' --model-name 'tfns.TFNS' --model-hyper-params '{"batch_size":2,"d_model":32,"lr":0.0005,"horizon":336,"seq_len":512,"dropout":0.0,"k":2,"patience":5,"patch_len":16,"stride":8,"heads":2,"tfi_layers":4,"loss":"MAE"}' --gpus 0 --num-workers 1 --timeout 60000 --save-path "TFNS/Electricity" 

python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "Electricity.csv" --strategy-args '{"horizon":720}' --model-name 'tfns.TFNS' --model-hyper-params '{"batch_size":4,"d_model":32,"lr":0.0005,"horizon":720,"seq_len":512,"dropout":0.0,"k":1,"patience":5,"patch_len":16,"stride":8,"heads":2,"tfi_layers":4,"loss":"MAE"}' --gpus 0 --num-workers 1 --timeout 60000 --save-path "TFNS/Electricity" 


