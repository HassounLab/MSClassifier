import torch
import pickle
import numpy as np

class ClassFPRanker(torch.nn.Module):
    
    def __init__(self, class_enc_ptr, classes_list, path_class_fp):
        super().__init__()

        self.class_enc_ptr = class_enc_ptr
        with open(path_class_fp, 'rb') as f:
            class_to_fp = pickle.load(f)

        fp_dims = class_to_fp[list(class_to_fp.keys())[0]].shape[0]

        self.fp_embs = []
        self.mask = []
        for curr_class in classes_list:
            if curr_class not in class_to_fp:
                self.fp_embs.append(np.zeros((1, fp_dims)))
                self.mask.append(False)
            else:
                self.fp_embs.append(class_to_fp[curr_class].reshape((1, -1)))
                self.mask.append(True)

        self.mask = torch.tensor(self.mask)

        self.fp_embs = np.vstack(self.fp_embs)
        self.fp_embs = torch.tensor(self.fp_embs)
        self.fp_embs = self.fp_embs/torch.max(self.fp_embs, dim=1, keepdim=True).values
        self.fp_embs[~self.mask] = 0

        self.fp_embs = self.fp_embs.to(torch.float)

        self.fp_embs = class_enc_ptr.get_model()(self.fp_embs)

    def forward(self, spec_emb):
        B_batch_size = spec_emb.shape[0]

        class_emb = self.fp_embs.type_as(spec_emb)
        
        sim = torch.nn.functional.cosine_similarity(
            spec_emb.unsqueeze(1),
            class_emb.unsqueeze(0),
            dim=2
        )

        scores = (sim + 1)/2
        scores[:, ~self.mask] = 0

        return scores
        
        

class ClassEmbRanker(torch.nn.Module):
    
    def __init__(self, class_emb_ptr, num_classes):
        super().__init__()
        
        self.class_emb_ptr = class_emb_ptr
        self.idx = torch.arange(num_classes)

    def forward(self, spec_emb):
        """
        :param spec_emb: embedding of each spectra in batch
        :type spec_emb: torch.tensor [B_batch_size x D_dim]
        """

        B_batch_size = spec_emb.shape[0]
        
        class_emb_model = self.class_emb_ptr.get_model()
        class_emb = class_emb_model(self.idx.type_as(spec_emb).to(torch.long))
        
        sim = torch.nn.functional.cosine_similarity(
            spec_emb.unsqueeze(1),
            class_emb.unsqueeze(0),
            dim=2
        )

        scores = (sim + 1)/2

        return scores
        
