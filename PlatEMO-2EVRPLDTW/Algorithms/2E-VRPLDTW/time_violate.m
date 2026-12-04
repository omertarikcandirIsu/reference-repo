function fvlt2 = time_violate(seq_sat, seq_cus, data, vrp2e)
    num_dep = size(vrp2e.rad_ds,1);
    num_sat = vrp2e.num_sat;
    num_cus = vrp2e.num_cus;

    %% -------- services / windows --------
    if isfield(data,'Services') && ~isempty(data.Services)
        service = data.Services(:)';
    elseif isfield(vrp2e,'service') && ~isempty(vrp2e.service)
        service = vrp2e.service(:)';
    else
        service = zeros(1, num_sat + num_cus);
    end

    if isfield(data,'Windows') && ~isempty(data.Windows)
        windows = data.Windows;
    elseif isfield(vrp2e,'Windows') && ~isempty(vrp2e.Windows)
        windows = vrp2e.Windows;
    else
        windows = [zeros(num_cus,1), inf(num_cus,1)];
    end

    %% -------- theta / loading parameter --------
    % tau_load = get_theta_value(data, vrp2e);
    tau_load = 5;

    %% -------- T1 / T2 --------
    T1 = [];
    if isfield(data,'T1') && ~isempty(data.T1)
        T1 = data.T1;
    end
    hasT2 = isfield(data,'T2') && ~isempty(data.T2);

    %% -------- compute truck arrival times along seq_sat --------
    time_first = zeros(1, numel(seq_sat));  % arrival before service

    if isfield(data,'time_first') && ~isempty(data.time_first) && numel(data.time_first) == numel(seq_sat)
        time_first = data.time_first(:)';
    elseif ~isempty(T1) && numel(seq_sat) >= 2
        try
            for i = 2:numel(seq_sat)
                prev = seq_sat(i-1);
                cur  = seq_sat(i);

                if prev <= num_dep
                    % depot -> satellite
                    time_first(i) = time_first(i-1) + T1(prev, cur - num_dep);
                else
                    % satellite -> satellite
                    sat_prev = prev - num_dep;
                    time_first(i) = time_first(i-1) + service(sat_prev) + T1(sat_prev, cur - num_dep);
                end
            end
        catch
            time_first(:) = 0;
        end
    end

    %% -------- satellite ready time --------
    % sat_ready(s) = truck arrival at satellite s + satellite handling time
    sat_ready = zeros(1, num_sat);
    for s = 1:num_sat
        node_id = num_dep + s;
        pos = find(seq_sat == node_id, 1, 'first');

        if ~isempty(pos)
            sat_ready(s) = time_first(pos) + service(s);
        else
            sat_ready(s) = 0;
        end
    end

    %% -------- empty second-echelon sequence --------
    fvlt2 = 0;
    if isempty(seq_cus)
        return;
    end

    sat_pos = find(seq_cus <= num_sat);
    if isempty(sat_pos)
        return;
    end

    %% ================================================================
    %  Critical equivalence:
    %  If theta = 0, use the original time-window evaluation logic.
    %  This ensures that the new function is exactly consistent with the
    %  previous evaluator under the standard benchmark setting.
    %% ================================================================
    if tau_load <= 1e-12
        fvlt2 = eval_without_loading_queue(seq_cus, sat_ready, service, windows, ...
                                           num_sat, vrp2e, data, hasT2);
        return;
    end

    %% -------- build subroute list --------
    nR = numel(sat_pos);
    sat_of_r = zeros(1, nR);
    cus_cell = cell(1, nR);
    firstE   = inf(1, nR);

    for r = 1:nR
        sidx = sat_pos(r);
        eidx = numel(seq_cus);

        if r < nR
            eidx = sat_pos(r+1) - 1;
        end

        nodes = seq_cus(sidx:eidx);  % [sat, c1, c2, ...]
        sat = nodes(1);
        cus = nodes(nodes > num_sat);

        sat_of_r(r) = sat;
        cus_cell{r} = cus;

        if ~isempty(cus)
            idx = cus(1) - num_sat;
            if idx >= 1 && idx <= size(windows,1)
                firstE(r) = windows(idx,1);
            end
        end
    end

    %% -------- queue simulation per satellite --------
    % q_end(s): time when the loading/preparation server at satellite s
    % becomes available again.
    q_end = sat_ready;

    for s = 1:num_sat

        ridx = find(sat_of_r == s);
        if isempty(ridx)
            continue;
        end

        % If the chromosome does not explicitly encode dispatch order among
        % routes from the same satellite, an earliest-first loading sequence
        % is used as a reasonable operational dispatch rule.
        [~, ord] = sortrows([firstE(ridx).', ridx(:)], [1 2]);
        ridx = ridx(ord);

        for ii = 1:numel(ridx)
            r = ridx(ii);
            cus = cus_cell{r};

            if isempty(cus)
                continue;
            end

            % Only outbound delivery parcels require loading/preparation.
            units = loading_units(vrp2e, data, cus, num_sat);

            if units > 0
                load_start = max(sat_ready(s), q_end(s));
                load_end   = load_start + tau_load * units;

                % Loading server is released after loading ends.
                % Ground waiting before takeoff does not block the next loading task.
                q_end(s) = load_end;
            else
                % Pure pickup route or no outbound delivery parcel:
                % no delivery-parcel loading queue is imposed.
                load_end = sat_ready(s);
            end

            % ------- first customer -------
            c1 = cus(1);
            fly1 = fly_time_min(s, c1, num_sat, vrp2e, data, hasT2);

            e1 = windows(c1 - num_sat, 1);
            l1 = windows(c1 - num_sat, 2);

            % Delayed takeoff is still allowed after loading is completed.
            depart = max(load_end, e1 - fly1);
            t_arr  = depart + fly1;

            if t_arr > l1
                fvlt2 = fvlt2 + (t_arr - l1);
            end

            if numel(service) >= c1
                t_prev = t_arr + service(c1);
            else
                t_prev = t_arr;
            end

            % ------- subsequent customers -------
            for k = 2:numel(cus)
                cur = cus(k);
                fly = fly_time_min(cus(k-1), cur, num_sat, vrp2e, data, hasT2);

                t_arr = t_prev + fly;

                e = windows(cur - num_sat, 1);
                l = windows(cur - num_sat, 2);

                if t_arr > l
                    fvlt2 = fvlt2 + (t_arr - l);
                end

                t_start = max(t_arr, e);

                if numel(service) >= cur
                    t_prev = t_start + service(cur);
                else
                    t_prev = t_start;
                end
            end
        end
    end
end

%% ========================================================================
%  Helper 1: theta value
%% ========================================================================
function tau_load = get_theta_value(data, vrp2e)
    % Default must be 0, otherwise theta=0 benchmark setting may be broken.
    tau_load = 0;

    if isfield(data,'theta') && ~isempty(data.theta)
        tau_load = data.theta;
    elseif isfield(data,'tau_load') && ~isempty(data.tau_load)
        tau_load = data.tau_load;
    elseif isfield(data,'LOAD_TIME_PER_UNIT') && ~isempty(data.LOAD_TIME_PER_UNIT)
        tau_load = data.LOAD_TIME_PER_UNIT;
    elseif isfield(data,'load_time_per_unit') && ~isempty(data.load_time_per_unit)
        tau_load = data.load_time_per_unit;
    elseif isfield(vrp2e,'theta') && ~isempty(vrp2e.theta)
        tau_load = vrp2e.theta;
    elseif isfield(vrp2e,'tau_load') && ~isempty(vrp2e.tau_load)
        tau_load = vrp2e.tau_load;
    end

    if ~isfinite(tau_load) || tau_load < 0
        tau_load = 0;
    end
end

%% ========================================================================
%  Helper 2: original evaluator logic when theta = 0
%% ========================================================================
function fvlt2 = eval_without_loading_queue(seq_cus, sat_ready, service, windows, ...
                                            num_sat, vrp2e, data, hasT2)
    fvlt2 = 0;

    sat_pos = find(seq_cus <= num_sat);
    if isempty(sat_pos)
        return;
    end

    for r = 1:numel(sat_pos)

        sidx = sat_pos(r);
        eidx = numel(seq_cus);

        if r < numel(sat_pos)
            eidx = sat_pos(r+1) - 1;
        end

        nodes = seq_cus(sidx:eidx);  % [sat, c1, c2, ...]
        sat = nodes(1);
        cus = nodes(nodes > num_sat);

        if isempty(cus)
            continue;
        end

        t_prev = sat_ready(sat);

        % First customer: delayed takeoff is allowed.
        c1 = cus(1);
        fly1 = fly_time_min(sat, c1, num_sat, vrp2e, data, hasT2);

        e1 = windows(c1 - num_sat, 1);
        l1 = windows(c1 - num_sat, 2);

        t_arr = max(t_prev + fly1, e1);

        if t_arr > l1
            fvlt2 = fvlt2 + (t_arr - l1);
        end

        if numel(service) >= c1
            t_prev = t_arr + service(c1);
        else
            t_prev = t_arr;
        end

        for k = 2:numel(cus)
            cur = cus(k);
            fly = fly_time_min(cus(k-1), cur, num_sat, vrp2e, data, hasT2);

            t_arr = t_prev + fly;

            e = windows(cur - num_sat, 1);
            l = windows(cur - num_sat, 2);

            if t_arr > l
                fvlt2 = fvlt2 + (t_arr - l);
            end

            t_start = max(t_arr, e);

            if numel(service) >= cur
                t_prev = t_start + service(cur);
            else
                t_prev = t_start;
            end
        end
    end
end

%% ========================================================================
%  Helper 3: flight time
%% ========================================================================
function fly = fly_time_min(from_node, to_node, num_sat, vrp2e, data, hasT2)
    % Return flight time in minutes from from_node to customer to_node.
    % Prefer data.T2 if available.
    if hasT2
        try
            fly = data.T2(from_node, to_node - num_sat);
            if isfinite(fly)
                return;
            end
        catch
        end
    end

    fly = vrp2e.dis_sc(from_node, to_node) / max(1e-9, vrp2e.V) * 60;
end

%% ========================================================================
%  Helper 4: loading units for outbound delivery parcels
%% ========================================================================
function units = loading_units(vrp2e, data, cus, num_sat)
    % Count the number of outbound delivery parcels that need loading.
    % By default, one delivery customer corresponds to one outbound delivery
    % parcel. If LOAD_UNIT_MODE = 'demand', demand quantity is used instead.

    units = 0;

    if isempty(cus)
        return;
    end

    unitMode = 'count';
    if isfield(data,'LOAD_UNIT_MODE') && ~isempty(data.LOAD_UNIT_MODE)
        try
            unitMode = lower(char(data.LOAD_UNIT_MODE));
        catch
            unitMode = 'count';
        end
    elseif isfield(vrp2e,'LOAD_UNIT_MODE') && ~isempty(vrp2e.LOAD_UNIT_MODE)
        try
            unitMode = lower(char(vrp2e.LOAD_UNIT_MODE));
        catch
            unitMode = 'count';
        end
    end

    for i = 1:numel(cus)
        node = cus(i);
        idx  = node - num_sat;

        isDel = is_delivery_customer(vrp2e, data, idx, node);

        if isDel
            if strcmp(unitMode, 'demand')
                dem = get_delivery_demand(vrp2e, data, idx, node);
                units = units + max(0, dem);
            else
                units = units + 1;
            end
        end
    end

    if ~isfinite(units) || units < 0
        units = 0;
    end
end

%% ========================================================================
%  Helper 5: identify delivery customers
%% ========================================================================
function isDel = is_delivery_customer(vrp2e, data, idx, node)
    % Try to identify whether a customer is a delivery customer.
    % Priority:
    %   1) type fields
    %   2) delivery demand fields
    %   3) pickup demand fields
    %   4) fallback: delivery

    isDel = true;

    % ----- type fields -----
    type_fields = {'type','cus_type','customer_type','Type','CustomerType'};

    for f = 1:numel(type_fields)
        fname = type_fields{f};

        if isfield(vrp2e, fname) && ~isempty(vrp2e.(fname))
            val = read_indexed_value(vrp2e.(fname), idx, node);
            if ~isempty(val)
                isDel = parse_delivery_type(val);
                return;
            end
        end

        if isfield(data, fname) && ~isempty(data.(fname))
            val = read_indexed_value(data.(fname), idx, node);
            if ~isempty(val)
                isDel = parse_delivery_type(val);
                return;
            end
        end
    end

    % ----- delivery demand fields -----
    del_fields = {'D_d','Dd','demand_d','delivery_demand','deliveryDemand','D_z_d'};

    for f = 1:numel(del_fields)
        fname = del_fields{f};

        if isfield(vrp2e, fname) && ~isempty(vrp2e.(fname))
            val = read_indexed_value(vrp2e.(fname), idx, node);
            if ~isempty(val)
                isDel = val > 0;
                return;
            end
        end

        if isfield(data, fname) && ~isempty(data.(fname))
            val = read_indexed_value(data.(fname), idx, node);
            if ~isempty(val)
                isDel = val > 0;
                return;
            end
        end
    end

    % ----- pickup demand fields -----
    pick_fields = {'D_p','Dp','demand_p','pickup_demand','pickupDemand','D_z_p'};

    for f = 1:numel(pick_fields)
        fname = pick_fields{f};

        if isfield(vrp2e, fname) && ~isempty(vrp2e.(fname))
            val = read_indexed_value(vrp2e.(fname), idx, node);
            if ~isempty(val)
                isDel = ~(val > 0);
                return;
            end
        end

        if isfield(data, fname) && ~isempty(data.(fname))
            val = read_indexed_value(data.(fname), idx, node);
            if ~isempty(val)
                isDel = ~(val > 0);
                return;
            end
        end
    end

    % If no type or demand information is available, fallback to delivery.
    % This keeps compatibility with old all-delivery benchmark instances.
    isDel = true;
end

%% ========================================================================
%  Helper 6: delivery demand value
%% ========================================================================
function dem = get_delivery_demand(vrp2e, data, idx, node)
    dem = 1;

    fields = {'D_d','Dd','demand_d','delivery_demand','deliveryDemand','D_z_d','demand'};

    for f = 1:numel(fields)
        fname = fields{f};

        if isfield(vrp2e, fname) && ~isempty(vrp2e.(fname))
            val = read_indexed_value(vrp2e.(fname), idx, node);
            if ~isempty(val)
                dem = val;
                return;
            end
        end

        if isfield(data, fname) && ~isempty(data.(fname))
            val = read_indexed_value(data.(fname), idx, node);
            if ~isempty(val)
                dem = val;
                return;
            end
        end
    end
end

%% ========================================================================
%  Helper 7: read indexed value
%% ========================================================================
function val = read_indexed_value(arr, idx, node)
    val = [];

    try
        if iscell(arr)
            if idx >= 1 && idx <= numel(arr)
                val = arr{idx};
                return;
            elseif node >= 1 && node <= numel(arr)
                val = arr{node};
                return;
            end
        elseif isstring(arr)
            if idx >= 1 && idx <= numel(arr)
                val = arr(idx);
                return;
            elseif node >= 1 && node <= numel(arr)
                val = arr(node);
                return;
            end
        elseif ischar(arr)
            val = arr;
            return;
        else
            vec = arr(:);
            if idx >= 1 && idx <= numel(vec)
                val = vec(idx);
                return;
            elseif node >= 1 && node <= numel(vec)
                val = vec(node);
                return;
            end
        end
    catch
        val = [];
    end
end

%% ========================================================================
%  Helper 8: parse type value
%% ========================================================================
function isDel = parse_delivery_type(val)
    isDel = true;

    try
        if ischar(val) || isstring(val)
            s = lower(strtrim(char(val)));

            if any(strcmp(s, {'delivery','deliver','d','del','send','dropoff'}))
                isDel = true;
            elseif any(strcmp(s, {'pickup','pick','p','collect','collection'}))
                isDel = false;
            else
                isDel = true;
            end

        elseif isnumeric(val) || islogical(val)
            % Default convention:
            % positive / 1 = delivery, non-positive / 0 = pickup
            isDel = double(val) > 0;
        else
            isDel = true;
        end
    catch
        isDel = true;
    end
end