#!/bin/bash

# ファイルの選択肢
options=("train_images_0" "train_images_1" "train_images_2" "train_images_3" "train_images_4" "test_images" "val_images")

echo "Hugging Face Token を入力してください:"
read -s HF_TOKEN

echo "ダウンロードするファイルを選んでください:"
select FILE in "${options[@]}"; do
  if [[ -n "$FILE" ]]; then
    break
  else
    echo "無効な選択です。もう一度選んでください。"
  fi
done

# 通知送信用関数（シェル終了時に呼ばれる）
notify_done() {
  curl -H "Title: Download Done" \
       -d "Finished at $(date --iso-8601=seconds)" \
       https://ntfy.sh/dataset_download_job
}

# シェル終了時に通知
trap notify_done EXIT

# ダウンロード実行
wget --header="Authorization: Bearer $HF_TOKEN" \
     -c "https://huggingface.co/datasets/ILSVRC/imagenet-1k/resolve/main/data/${FILE}.tar.gz"