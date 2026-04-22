import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import numpy as np
import torch.utils.data as data
import scipy.sparse as sp
import os
import gc
import configparser
import time
import argparse
from torch.utils.tensorboard import SummaryWriter


def data_param_prepare(config_file):
    config = configparser.ConfigParser()
    config.read(config_file, encoding='utf-8')

    params = {}

    embedding_dim = config.getint('Model', 'embedding_dim')
    params['embedding_dim'] = embedding_dim
    ii_neighbor_num = config.getint('Model', 'ii_neighbor_num')
    params['ii_neighbor_num'] = ii_neighbor_num
    model_save_path = config['Model']['model_save_path']
    params['model_save_path'] = model_save_path
    max_epoch = config.getint('Model', 'max_epoch')
    params['max_epoch'] = max_epoch

    params['enable_tensorboard'] = config.getboolean('Model', 'enable_tensorboard')

    initial_weight = config.getfloat('Model', 'initial_weight')
    params['initial_weight'] = initial_weight

    dataset = config['Training']['dataset']
    params['dataset'] = dataset
    train_file_path = config['Training']['train_file_path']
    gpu = config['Training']['gpu']
    params['gpu'] = gpu

    device = torch.device('cuda:' + params['gpu'] if torch.cuda.is_available() else "cpu")
    params['device'] = device
    lr = config.getfloat('Training', 'learning_rate')
    params['lr'] = lr
    batch_size = config.getint('Training', 'batch_size')
    params['batch_size'] = batch_size
    early_stop_epoch = config.getint('Training', 'early_stop_epoch')
    params['early_stop_epoch'] = early_stop_epoch
    w1 = config.getfloat('Training', 'w1')
    w2 = config.getfloat('Training', 'w2')
    w3 = config.getfloat('Training', 'w3')
    w4 = config.getfloat('Training', 'w4')
    params['w1'] = w1
    params['w2'] = w2
    params['w3'] = w3
    params['w4'] = w4
    negative_num = config.getint('Training', 'negative_num')
    negative_weight = config.getfloat('Training', 'negative_weight')
    params['negative_num'] = negative_num
    params['negative_weight'] = negative_weight

    gamma = config.getfloat('Training', 'gamma')
    params['gamma'] = gamma
    lambda_ = config.getfloat('Training', 'lambda')
    params['lambda'] = lambda_
    sampling_sift_pos = config.getboolean('Training', 'sampling_sift_pos')
    params['sampling_sift_pos'] = sampling_sift_pos

    # ---- 增强采样策略 ----
    params['sampling_strategy'] = 'context_enhanced'
    params['pa_candidates'] = 300
    # ---- 策略定义结束 ----

    test_batch_size = config.getint('Testing', 'test_batch_size')
    params['test_batch_size'] = test_batch_size
    topk = config.getint('Testing', 'topk')
    params['topk'] = topk

    test_file_path = config['Testing']['test_file_path']

    # 数据加载
    train_data, test_data, train_mat, user_num, item_num, constraint_mat = load_data(train_file_path, test_file_path)
    train_loader = data.DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=5)
    test_loader = data.DataLoader(list(range(user_num)), batch_size=test_batch_size, shuffle=False, num_workers=5)

    params['user_num'] = user_num
    params['item_num'] = item_num

    mask = torch.zeros(user_num, item_num)
    interacted_items = [[] for _ in range(user_num)]
    for (u, i) in train_data:
        mask[u][i] = -np.inf
        interacted_items[u].append(i)

    test_ground_truth_list = [[] for _ in range(user_num)]
    for (u, i) in test_data:
        test_ground_truth_list[u].append(i)

    ii_cons_mat_path = './' + dataset + '_ii_constraint_mat'
    ii_neigh_mat_path = './' + dataset + '_ii_neighbor_mat'

    if os.path.exists(ii_cons_mat_path):
        ii_constraint_mat = pload(ii_cons_mat_path)
        ii_neighbor_mat = pload(ii_neigh_mat_path)
    else:
        ii_neighbor_mat, ii_constraint_mat = get_ii_constraint_mat(train_mat, ii_neighbor_num)
        pstore(ii_neighbor_mat, ii_neigh_mat_path)
        pstore(ii_constraint_mat, ii_cons_mat_path)

    uu_cons_mat_path = './' + dataset + '_uu_constraint_mat'
    uu_neigh_mat_path = './' + dataset + '_uu_neighbor_mat'

    if os.path.exists(uu_cons_mat_path):
        uu_constraint_mat = pload(uu_cons_mat_path)
        uu_neighbor_mat = pload(uu_neigh_mat_path)
    else:
        uu_neighbor_mat, uu_constraint_mat = get_uu_constraint_mat(train_mat, ii_neighbor_num)
        pstore(uu_neighbor_mat, uu_neigh_mat_path)
        pstore(uu_constraint_mat, uu_cons_mat_path)

    return params, constraint_mat, ii_constraint_mat, ii_neighbor_mat, uu_constraint_mat, uu_neighbor_mat, train_loader, test_loader, mask, test_ground_truth_list, interacted_items


def load_data(train_file, test_file):
    trainUniqueUsers, trainItem, trainUser = [], [], []
    testUniqueUsers, testItem, testUser = [], [], []
    n_user, m_item = 0, 0
    trainDataSize, testDataSize = 0, 0
    with open(train_file, 'r') as f:
        for l in f.readlines():
            if len(l) > 0:
                l = l.strip('\n').split(' ')
                items = [int(i) for i in l[1:]]
                uid = int(l[0])
                trainUniqueUsers.append(uid)
                trainUser.extend([uid] * len(items))
                trainItem.extend(items)
                if items:
                    m_item = max(m_item, max(items))
                n_user = max(n_user, uid)
                trainDataSize += len(items)

    with open(test_file) as f:
        for l in f.readlines():
            if len(l) > 0:
                l = l.strip('\n').split(' ')
                try:
                    items = [int(i) for i in l[1:]]
                except:
                    items = []
                uid = int(l[0])
                testUniqueUsers.append(uid)
                testUser.extend([uid] * len(items))
                testItem.extend(items)
                if items:
                    try:
                        m_item = max(m_item, max(items))
                    except:
                        pass
                n_user = max(n_user, uid)
                testDataSize += len(items)

    n_user += 1
    m_item += 1

    train_data = [[trainUser[i], trainItem[i]] for i in range(len(trainUser))]
    test_data = [[testUser[i], testItem[i]] for i in range(len(testUser))]

    train_mat = sp.dok_matrix((n_user, m_item), dtype=np.float32)
    for x in train_data:
        train_mat[x[0], x[1]] = 1.0

    items_D = np.sum(train_mat, axis=0).reshape(-1)
    users_D = np.sum(train_mat, axis=1).reshape(-1)
    users_D[users_D == 0] = 1e-8

    beta_uD = (np.sqrt(users_D + 1) / users_D).reshape(-1, 1)
    beta_iD = (1 / np.sqrt(items_D + 1)).reshape(1, -1)

    constraint_mat = {"beta_uD": torch.from_numpy(beta_uD).reshape(-1),
                      "beta_iD": torch.from_numpy(beta_iD).reshape(-1)}
    return train_data, test_data, train_mat, n_user, m_item, constraint_mat


def compute_item_similarity_matrix(train_mat):
    item_vectors = train_mat.T.toarray()
    norms = np.linalg.norm(item_vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-6
    normalized_item_vectors = item_vectors / norms
    similarity_matrix = np.dot(normalized_item_vectors, normalized_item_vectors.T)
    return torch.from_numpy(similarity_matrix).float()


def compute_user_similarity_matrix(train_mat):
    user_vectors = train_mat.toarray()
    norms = np.linalg.norm(user_vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-6
    normalized_user_vectors = user_vectors / norms
    similarity_matrix = np.dot(normalized_user_vectors, normalized_user_vectors.T)
    return torch.from_numpy(similarity_matrix).float()


def get_ii_constraint_mat(train_mat, num_neighbors, sim_weight=0.2, ii_diagonal_zero=False):
    print('Computing Omega for the item-item graph (HPE-GCN Fast Mode)... ')
    item_vectors = train_mat.T.toarray()
    norms = np.linalg.norm(item_vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-6
    normalized_item_vectors = item_vectors / norms

    A = train_mat.T.dot(train_mat)
    n_items = A.shape[0]
    res_mat = torch.zeros((n_items, num_neighbors))
    res_sim_mat = torch.zeros((n_items, num_neighbors))

    if ii_diagonal_zero:
        A[range(n_items), range(n_items)] = 0

    items_D = np.array(np.sum(A, axis=0)).flatten()
    users_D = np.array(np.sum(A, axis=1)).flatten()

    users_D[users_D == 0] = 1e-8
    items_D[items_D == 0] = 1e-8

    beta_uD = (np.sqrt(users_D + 1) / users_D).reshape(-1, 1)
    beta_iD = (1 / np.sqrt(items_D + 1)).reshape(1, -1)

    batch_size = 2000
    for start_idx in range(0, n_items, batch_size):
        end_idx = min(start_idx + batch_size, n_items)
        A_batch = A[start_idx:end_idx].toarray()
        batch_beta_uD = beta_uD[start_idx:end_idx]
        cooccurrence_batch = (batch_beta_uD * beta_iD) * A_batch
        cosine_batch = np.dot(normalized_item_vectors[start_idx:end_idx], normalized_item_vectors.T)
        row_batch = (1 - sim_weight) * cooccurrence_batch + sim_weight * cosine_batch

        if ii_diagonal_zero:
            np.fill_diagonal(row_batch[:, start_idx:end_idx], 0)

        row_batch_tensor = torch.from_numpy(row_batch).float()
        batch_sims, batch_idxs = torch.topk(row_batch_tensor, num_neighbors, dim=1)
        res_mat[start_idx:end_idx] = batch_idxs
        res_sim_mat[start_idx:end_idx] = batch_sims
        print('i-i constraint matrix batch {}~{} / {} ok'.format(start_idx, end_idx, n_items))

    print('Computation Omega OK!')
    return res_mat.long(), res_sim_mat.float()


def get_uu_constraint_mat(train_mat, num_neighbors, sim_weight=0.4, ii_diagonal_zero=False):
    print('Computing Omega for the user-user graph (HPE-GCN)... ')
    A = train_mat.dot(train_mat.T)
    n_users = A.shape[0]
    res_mat = torch.zeros((n_users, num_neighbors))
    res_sim_mat = torch.zeros((n_users, num_neighbors))

    if ii_diagonal_zero:
        A[range(n_users), range(n_users)] = 0
    users_D = np.sum(A, axis=1).reshape(-1)
    items_D = np.sum(A, axis=0).reshape(-1)
    users_D[users_D == 0] = 1e-8
    items_D[items_D == 0] = 1e-8
    beta_uD = (np.sqrt(users_D + 1) / users_D).reshape(-1, 1)
    beta_iD = (1 / np.sqrt(items_D + 1)).reshape(1, -1)
    all_uu_constraint_mat = torch.from_numpy(beta_uD.dot(beta_iD))
    user_similarity_mat = compute_user_similarity_matrix(train_mat)

    for i in range(n_users):
        cooccurrence_score = all_uu_constraint_mat[i] * torch.from_numpy(A[i].toarray()[0])
        cosine_score = user_similarity_mat[i]
        row = (1 - sim_weight) * cooccurrence_score + sim_weight * cosine_score
        if ii_diagonal_zero:
            row[i] = 0
        row_sims, row_idxs = torch.topk(row, num_neighbors)
        res_mat[i] = row_idxs
        res_sim_mat[i] = row_sims
        if i % 15000 == 0:
            print(f'User-user constraint matrix {i} ok')
    print('Computation Omega OK!')
    return res_mat.long(), res_sim_mat.float()


def pload(path):
    with open(path, 'rb') as f:
        res = pickle.load(f)
    print('load path = {} object'.format(path))
    return res


def pstore(x, path):
    with open(path, 'wb') as f:
        pickle.dump(x, f)
    print('store object in path = {} ok'.format(path))


def Sampling(pos_train_data, item_num, interacted_items, model, params):
    sampling_strategy = params.get('sampling_strategy', 'random')
    users, pos_items = pos_train_data[0], pos_train_data[1]

    if sampling_strategy == 'context_enhanced':
        device = model.get_device()
        batch_size = len(users)
        neg_ratio = params['negative_num']
        num_candidates = params['pa_candidates']

        if num_candidates < neg_ratio:
            num_candidates = neg_ratio

        user_embeds_contextual = model.get_contextual_user_embeds(users.to(device), pos_items.to(device))

        with torch.no_grad():
            candidate_negs = torch.randint(0, item_num, (batch_size, num_candidates), device=device)
            candidate_embeds = model.item_embeds(candidate_negs)
            contextual_user_embeds_exp = user_embeds_contextual.unsqueeze(1)
            scores = (contextual_user_embeds_exp * candidate_embeds).sum(dim=-1)
            _, top_k_indices = torch.topk(scores, k=neg_ratio, dim=1)
            neg_items = torch.gather(candidate_negs, 1, top_k_indices)

        return users, pos_items, neg_items.cpu()

    else:
        neg_candidates = np.arange(item_num)
        sampling_sift_pos = params['sampling_sift_pos']
        neg_ratio = params['negative_num']

        if sampling_sift_pos:
            neg_items_list = []
            for u in users.numpy():
                probs = np.ones(item_num)
                if u < len(interacted_items) and interacted_items[u]:
                    probs[interacted_items[u]] = 0
                probs /= (np.sum(probs) if np.sum(probs) > 0 else 1.0)
                u_neg_items = np.random.choice(neg_candidates, size=neg_ratio, p=probs, replace=True).reshape(1, -1)
                neg_items_list.append(u_neg_items)
            neg_items_np = np.concatenate(neg_items_list, axis=0)
        else:
            neg_items_np = np.random.choice(neg_candidates, (len(users), neg_ratio), replace=True)

        neg_items = torch.from_numpy(neg_items_np)
        return users, pos_items, neg_items


class HPEGCN(nn.Module):
    def __init__(self, params, constraint_mat, ii_constraint_mat, ii_neighbor_mat, uu_constraint_mat, uu_neighbor_mat):
        super(HPEGCN, self).__init__()
        self.user_num = params['user_num']
        self.item_num = params['item_num']
        self.embedding_dim = params['embedding_dim']
        self.w1 = params['w1']
        self.w2 = params['w2']
        self.w3 = params['w3']
        self.w4 = params['w4']

        self.negative_weight = params['negative_weight']
        self.gamma = params['gamma']
        self.lambda_ = params['lambda']

        self.user_embeds = nn.Embedding(self.user_num, self.embedding_dim)
        self.item_embeds = nn.Embedding(self.item_num, self.embedding_dim)

        self.scaling_mlp = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(self.embedding_dim // 2, 1),
            nn.Sigmoid()
        )

        self.constraint_mat = constraint_mat
        self.ii_constraint_mat = ii_constraint_mat
        self.ii_neighbor_mat = ii_neighbor_mat
        self.uu_constraint_mat = uu_constraint_mat
        self.uu_neighbor_mat = uu_neighbor_mat

        self.initial_weight = params['initial_weight']
        self.initial_weights()

    def initial_weights(self):
        nn.init.normal_(self.user_embeds.weight, std=self.initial_weight)
        nn.init.normal_(self.item_embeds.weight, std=self.initial_weight)

    def get_contextual_user_embeds(self, users, pos_items):
        user_embeds = self.user_embeds(users)
        pos_item_embeds = self.item_embeds(pos_items)
        mlp_input = torch.cat([user_embeds, pos_item_embeds], dim=-1)
        scale = self.scaling_mlp(mlp_input) * 0.2
        user_embeds_contextual = user_embeds + scale * pos_item_embeds
        user_embeds_contextual = F.normalize(user_embeds_contextual, p=2, dim=-1)
        return user_embeds_contextual

    def get_omegas(self, users, pos_items, neg_items):
        device = self.get_device()
        if self.w2 > 0:
            pos_weight = torch.mul(self.constraint_mat['beta_uD'][users.long()],
                                   self.constraint_mat['beta_iD'][pos_items.long()]).to(device)
            pos_weight = self.w1 + self.w2 * pos_weight
        else:
            pos_weight = self.w1 * torch.ones(len(pos_items)).to(device)

        if self.w4 > 0:
            neg_weight = torch.mul(
                torch.repeat_interleave(self.constraint_mat['beta_uD'][users.long()], neg_items.size(1)),
                self.constraint_mat['beta_iD'][neg_items.flatten().long()]
            ).to(device)
            neg_weight = self.w3 + self.w4 * neg_weight
        else:
            neg_weight = self.w3 * torch.ones(neg_items.size(0) * neg_items.size(1)).to(device)

        return torch.cat((pos_weight, neg_weight))

    def cal_loss_L(self, users, pos_items, neg_items, omega_weight):
        device = self.get_device()
        user_embeds = self.user_embeds(users)
        pos_embeds = self.item_embeds(pos_items)
        neg_embeds = self.item_embeds(neg_items)
        pos_scores = (user_embeds * pos_embeds).sum(dim=-1)
        user_embeds_uns = user_embeds.unsqueeze(1)
        neg_scores = (user_embeds_uns * neg_embeds).sum(dim=-1)

        neg_labels = torch.zeros(neg_scores.size()).to(device)
        neg_loss = F.binary_cross_entropy_with_logits(neg_scores, neg_labels,
                                                      weight=omega_weight[len(pos_scores):].view(neg_scores.size()),
                                                      reduction='none').mean(dim=-1)

        pos_labels = torch.ones(pos_scores.size()).to(device)
        pos_loss = F.binary_cross_entropy_with_logits(pos_scores, pos_labels, weight=omega_weight[:len(pos_scores)],
                                                      reduction='none')

        loss = pos_loss + neg_loss * self.negative_weight
        return loss.sum()

    def cal_loss_I(self, users, pos_items):
        device = self.get_device()
        neighbor_embeds = self.item_embeds(self.ii_neighbor_mat[pos_items.long()].to(device))
        sim_scores = self.ii_constraint_mat[pos_items.long()].to(device)
        user_embeds = self.user_embeds(users).unsqueeze(1)
        loss = -sim_scores * F.logsigmoid((user_embeds * neighbor_embeds).sum(dim=-1))
        return loss.sum()

    def cal_loss_U(self, users, pos_items):
        device = self.get_device()
        neighbor_embeds = self.user_embeds(self.uu_neighbor_mat[users.long()].to(device))
        sim_scores = self.uu_constraint_mat[users.long()].to(device)
        user_embeds = self.user_embeds(users).unsqueeze(1)
        loss = -sim_scores * F.logsigmoid((user_embeds * neighbor_embeds).sum(dim=-1))
        return loss.sum()

    def norm_loss(self):
        loss = 0.0
        for parameter in self.parameters():
            loss += torch.sum(parameter ** 2)
        return loss / 2

    def forward(self, users, pos_items, neg_items):
        omega_weight = self.get_omegas(users, pos_items, neg_items)
        loss = self.cal_loss_L(users, pos_items, neg_items, omega_weight)
        loss += self.gamma * self.norm_loss()
        loss += self.lambda_ * self.cal_loss_I(users, pos_items)
        loss += self.lambda_ * self.cal_loss_U(users, pos_items)
        return loss

    def test_foward(self, users):
        items = torch.arange(self.item_num).to(users.device)
        user_embeds = self.user_embeds(users)
        item_embeds = self.item_embeds(items)
        return user_embeds.mm(item_embeds.t())

    def get_device(self):
        return self.user_embeds.weight.device


def train(model, optimizer, train_loader, test_loader, mask, test_ground_truth_list, interacted_items, params):
    device = params['device']
    best_epoch, best_recall, best_ndcg = 0, 0, 0
    early_stop_count = 0
    early_stop = False

    batches = len(train_loader.dataset) // params['batch_size']
    if len(train_loader.dataset) % params['batch_size'] != 0:
        batches += 1
    print('Total training batches = {}'.format(batches))

    writer = SummaryWriter() if params['enable_tensorboard'] else None

    for epoch in range(params['max_epoch']):
        model.train()
        start_time = time.time()
        for batch, x in enumerate(train_loader):
            users, pos_items, neg_items_cpu = Sampling(x, params['item_num'], interacted_items, model, params)
            users, pos_items, neg_items = users.to(device), pos_items.to(device), neg_items_cpu.to(device)
            model.zero_grad()
            loss = model(users, pos_items, neg_items)
            if writer: writer.add_scalar("Loss/train_batch", loss, batches * epoch + batch)
            loss.backward()
            optimizer.step()

        train_time = time.strftime("%H: %M: %S", time.gmtime(time.time() - start_time))
        if writer: writer.add_scalar("Loss/train_epoch", loss, epoch)

        if epoch % 5 == 0 or epoch >= 50:
            start_time = time.time()
            F1_score, Precision, Recall, NDCG = test(model, test_loader, test_ground_truth_list, mask, params['topk'],
                                                     params['user_num'])
            if writer:
                writer.add_scalar('Results/recall@20', Recall, epoch)
                writer.add_scalar('Results/ndcg@20', NDCG, epoch)
            test_time = time.strftime("%H: %M: %S", time.gmtime(time.time() - start_time))

            print(f'Epoch {epoch}: train={train_time}, test={test_time}')
            print(f"Loss = {loss.item():.5f}, Recall: {Recall:.5f}, NDCG: {NDCG:.5f}")

            if Recall > best_recall:
                best_recall, best_ndcg, best_epoch = Recall, NDCG, epoch
                early_stop_count = 0
                torch.save(model.state_dict(), params['model_save_path'])
            else:
                early_stop_count += 1
                if early_stop_count == params['early_stop_epoch']: early_stop = True

        if early_stop:
            print(f'Early stop at {epoch}. Best Recall={best_recall:.5f} at epoch {best_epoch}')
            break

    if writer: writer.close()
    print('Training end!')


def RecallPrecision_ATk(test_data, r, k):
    right_pred = r[:, :k].sum(1)
    precis_n = k
    recall_n = np.array([len(test_data[i]) for i in range(len(test_data))])
    recall_n = np.where(recall_n != 0, recall_n, 1)
    recall = np.sum(right_pred / recall_n)
    precis = np.sum(right_pred) / precis_n
    return {'recall': recall, 'precision': precis}


def NDCGatK_r(test_data, r, k):
    pred_data = r[:, :k]
    test_matrix = np.zeros((len(pred_data), k))
    for i, items in enumerate(test_data):
        length = k if k <= len(items) else len(items)
        test_matrix[i, :length] = 1
    idcg = np.sum(test_matrix * 1. / np.log2(np.arange(2, k + 2)), axis=1)
    dcg = np.sum(pred_data * (1. / np.log2(np.arange(2, k + 2))), axis=1)
    idcg[idcg == 0.] = 1.
    ndcg_res = dcg / idcg
    ndcg_res[np.isnan(ndcg_res)] = 0.
    return np.sum(ndcg_res)


def getLabel(test_data, pred_data):
    r = []
    for i in range(len(test_data)):
        groundTrue = test_data[i]
        predictTopK = pred_data[i]
        pred = list(map(lambda x: x in groundTrue, predictTopK))
        r.append(np.array(pred).astype("float"))
    return np.array(r).astype('float')


def test_one_batch(X, k):
    sorted_items = X[0].numpy()
    groundTrue = X[1]
    r = getLabel(groundTrue, sorted_items)
    ret = RecallPrecision_ATk(groundTrue, r, k)
    return ret['precision'], ret['recall'], NDCGatK_r(groundTrue, r, k)


def test(model, test_loader, test_ground_truth_list, mask, topk, n_user):
    rating_list, groundTrue_list = [], []
    with torch.no_grad():
        model.eval()
        for batch_users in test_loader:
            batch_users = batch_users.to(model.get_device())
            rating = model.test_foward(batch_users).cpu()
            rating += mask[batch_users]
            _, rating_K = torch.topk(rating, k=topk)
            rating_list.append(rating_K)
            groundTrue_list.append([test_ground_truth_list[u] for u in batch_users])

    Recall, Precision, NDCG = 0, 0, 0
    for x in zip(rating_list, groundTrue_list):
        p, r, n = test_one_batch(x, topk)
        Precision += p
        Recall += r
        NDCG += n

    Precision /= n_user
    Recall /= n_user
    NDCG /= n_user
    F1 = 2 * (Precision * Recall) / (Precision + Recall) if (Precision + Recall) > 0 else 0
    return F1, Precision, Recall, NDCG


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, default='config.ini', help='config file path')
    args = parser.parse_args()

    if not os.path.exists(args.config_file):
        print(f"Error: '{args.config_file}' not found.")
        exit()

    print('###################### HPE-GCN ######################')
    print('Loading Configuration...')
    params, constraint_mat, ii_constraint_mat, ii_neighbor_mat, uu_constraint_mat, uu_neighbor_mat, train_loader, test_loader, mask, test_ground_truth_list, interacted_items = data_param_prepare(
        args.config_file)

    print('Configuration Loaded:')
    for key, val in params.items():
        print(f"{key:<25}: {val}")

    hpegcn_model = HPEGCN(params, constraint_mat, ii_constraint_mat, ii_neighbor_mat, uu_constraint_mat,
                          uu_neighbor_mat)
    hpegcn_model = hpegcn_model.to(params['device'])
    optimizer = torch.optim.Adam(hpegcn_model.parameters(), lr=params['lr'])

    train(hpegcn_model, optimizer, train_loader, test_loader, mask, test_ground_truth_list, interacted_items, params)
    print('END')