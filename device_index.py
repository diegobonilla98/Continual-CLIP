import numpy as np
import torch


class DeviceIndex:
    def __init__(self, gallery, device="cuda"):
        self.gallery = gallery
        self.device = torch.device(device)
        self.vectors = torch.empty(gallery.vectors.shape, dtype=torch.float32, device=self.device)
        for start in range(0,len(gallery.vectors),32768):
            block = np.array(gallery.vectors[start:start+32768],copy=True,order="C")
            self.vectors[start:start+len(block)].copy_(torch.from_numpy(block))

    def search(self, query, excluded, top_k):
        if top_k<1:
            raise ValueError("top_k must be positive")
        count = min(top_k,len(self.vectors)-len(excluded))
        if not count:
            return np.empty(0,dtype=np.intp), np.empty(0,dtype=np.float32)
        with torch.inference_mode():
            vector = torch.as_tensor(query,dtype=torch.float32,device=self.device)
            scores = self.vectors @ vector
            excluded_tensor = torch.as_tensor(excluded,dtype=torch.int64,device=self.device)
            scores[excluded_tensor] = -torch.inf
            probe = min(count+1,len(self.vectors))
            values, indices = torch.topk(scores,probe)
            scores_cpu = values.cpu().numpy()
            indices_cpu = indices.cpu().numpy()
            if probe>count and scores_cpu[count]==scores_cpu[count-1]:
                threshold = scores_cpu[count-1].item()
                tied_indices = torch.nonzero(scores==threshold).flatten()[:count].cpu().numpy()
                higher = scores_cpu>threshold
                pick = tied_indices[:count-int(higher.sum())]
                indices_cpu = np.concatenate([indices_cpu[higher],pick])
                scores_cpu = np.concatenate([scores_cpu[higher], np.full(len(pick),threshold,dtype=np.float32)])
            order = np.lexsort((indices_cpu[:count],-scores_cpu[:count]))
            return indices_cpu[order], scores_cpu[order]
